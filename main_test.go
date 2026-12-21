package main

import (
	"database/sql"
	"encoding/json"
	"flag"
	"html"
	"image"
	"image/jpeg"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"testing"

	sqlite_vec "github.com/asg017/sqlite-vec-go-bindings/cgo"
)

func TestMain(m *testing.M) {
	sqlite_vec.Auto()
	os.Exit(m.Run())
}

func newTestDB(t *testing.T) (*sql.DB, string) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "test.db")
	db, err := initDatabase(path)
	if err != nil {
		t.Fatalf("initDatabase: %v", err)
	}
	t.Cleanup(func() { db.Close() })
	return db, path
}

// testEmbedding returns a unit vector pointing along dimension i.
func testEmbedding(i int) []float32 {
	v := make([]float32, embeddingDimensions)
	v[i] = 1
	return v
}

func countRows(t *testing.T, db *sql.DB, query string, args ...any) int {
	t.Helper()
	var n int
	if err := db.QueryRow(query, args...).Scan(&n); err != nil {
		t.Fatalf("%s: %v", query, err)
	}
	return n
}

// assertIndexesConsistent checks that the vec and fts tables have exactly one
// row per image and none for ids that no longer exist.
func assertIndexesConsistent(t *testing.T, db *sql.DB) {
	t.Helper()
	images := countRows(t, db, `SELECT COUNT(*) FROM image_descriptions`)
	if n := countRows(t, db, `SELECT COUNT(*) FROM vec_descriptions`); n != images {
		t.Errorf("vec_descriptions has %d rows, want %d", n, images)
	}
	if n := countRows(t, db, `SELECT COUNT(*) FROM fts_descriptions`); n != images {
		t.Errorf("fts_descriptions has %d rows, want %d", n, images)
	}
	if n := countRows(t, db, `SELECT COUNT(*) FROM vec_photos WHERE rowid NOT IN (SELECT id FROM image_descriptions)`); n != 0 {
		t.Errorf("%d orphaned photo rows", n)
	}
	if n := countRows(t, db, `SELECT COUNT(*) FROM vec_descriptions WHERE rowid NOT IN (SELECT id FROM image_descriptions)`); n != 0 {
		t.Errorf("%d orphaned vec rows", n)
	}
}

func TestParseArgs(t *testing.T) {
	tests := []struct {
		args       []string
		db         string
		positional []string
	}{
		{[]string{"-db", "x.db", "pics"}, "x.db", []string{"pics"}},
		{[]string{"pics", "-db", "x.db"}, "x.db", []string{"pics"}},
		{[]string{"pics"}, "default.db", []string{"pics"}},
		{nil, "default.db", nil},
	}
	for _, tt := range tests {
		fs := flag.NewFlagSet("test", flag.ContinueOnError)
		db := fs.String("db", "default.db", "")
		got := parseArgs(fs, tt.args)
		if *db != tt.db {
			t.Errorf("parseArgs(%q): db = %q, want %q", tt.args, *db, tt.db)
		}
		if strings.Join(got, ",") != strings.Join(tt.positional, ",") {
			t.Errorf("parseArgs(%q) = %q, want %q", tt.args, got, tt.positional)
		}
	}
}

func TestStoreReplaceKeepsID(t *testing.T) {
	db, _ := newTestDB(t)
	path := filepath.Join(t.TempDir(), "a.jpg")

	if err := storeImageDescription(db, path, "first", "test", testEmbedding(0), nil); err != nil {
		t.Fatal(err)
	}
	var id1 int64
	db.QueryRow(`SELECT id FROM image_descriptions WHERE path = ?`, path).Scan(&id1)

	if err := storeImageDescription(db, path, "second", "test", testEmbedding(1), nil); err != nil {
		t.Fatal(err)
	}
	var id2 int64
	var desc string
	db.QueryRow(`SELECT id, description FROM image_descriptions WHERE path = ?`, path).Scan(&id2, &desc)

	if id1 != id2 {
		t.Errorf("replace changed id from %d to %d", id1, id2)
	}
	if desc != "second" {
		t.Errorf("description = %q, want %q", desc, "second")
	}
	if n := countRows(t, db, `SELECT COUNT(*) FROM fts_descriptions WHERE fts_descriptions MATCH 'first'`); n != 0 {
		t.Errorf("old description still in FTS index")
	}
	assertIndexesConsistent(t, db)
}

func TestInitDatabaseRemovesOrphans(t *testing.T) {
	db, path := newTestDB(t)
	if err := storeImageDescription(db, filepath.Join(t.TempDir(), "a.jpg"), "kept", "test", testEmbedding(0), nil); err != nil {
		t.Fatal(err)
	}
	blob, _ := sqlite_vec.SerializeFloat32(testEmbedding(1))
	if _, err := db.Exec(`INSERT INTO vec_descriptions (rowid, embedding) VALUES (999, ?)`, blob); err != nil {
		t.Fatal(err)
	}
	if _, err := db.Exec(`INSERT INTO fts_descriptions (rowid, description) VALUES (999, 'orphan')`); err != nil {
		t.Fatal(err)
	}
	db.Close()

	db, err := initDatabase(path)
	if err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	assertIndexesConsistent(t, db)
	if n := countRows(t, db, `SELECT COUNT(*) FROM image_descriptions`); n != 1 {
		t.Errorf("image_descriptions has %d rows, want 1", n)
	}
}

func TestHybridSearchPathFilter(t *testing.T) {
	db, _ := newTestDB(t)
	dir := t.TempDir()
	inside := filepath.Join(dir, "my_trip", "a.jpg")
	// "_" is a LIKE wildcard; a sibling folder must not match the filter.
	outside := filepath.Join(dir, "myXtrip", "b.jpg")
	for i, p := range []string{inside, outside} {
		if err := storeImageDescription(db, p, "a sunset", "test", testEmbedding(i), nil); err != nil {
			t.Fatal(err)
		}
	}
	query, _ := sqlite_vec.SerializeFloat32(testEmbedding(0))

	all, err := hybridSearch(db, query, nil, "sunset", 10, "")
	if err != nil {
		t.Fatal(err)
	}
	if len(all) != 2 {
		t.Fatalf("unfiltered search returned %d results, want 2", len(all))
	}
	if all[0].Path != inside {
		t.Errorf("best match = %s, want %s", all[0].Path, inside)
	}

	filtered, err := hybridSearch(db, query, nil, "sunset", 10, filepath.Join(dir, "my_trip")+string(filepath.Separator))
	if err != nil {
		t.Fatal(err)
	}
	for _, r := range filtered {
		if r.Path != inside {
			t.Errorf("path filter returned %s", r.Path)
		}
	}
}

func TestRenderResultsEscaping(t *testing.T) {
	path := `/photos/it's here/bob's "x" <pic>.png`
	rec := httptest.NewRecorder()
	renderResults(rec, []SearchResult{{
		Filename:    filepath.Base(path),
		Path:        path,
		Description: "<script>alert(1)</script>",
		Thumbnail:   "AAAA",
	}})
	body := rec.Body.String()

	if strings.Contains(body, "<script>") || strings.Contains(body, "<pic>") {
		t.Errorf("unescaped content in output:\n%s", body)
	}
	if !strings.Contains(body, `src="data:image/jpeg;base64,AAAA"`) {
		t.Errorf("thumbnail data URL missing:\n%s", body)
	}

	m := regexp.MustCompile(`hx-vals="([^"]*)"`).FindStringSubmatch(body)
	if m == nil {
		t.Fatalf("no hx-vals attribute:\n%s", body)
	}
	var vals map[string]string
	if err := json.Unmarshal([]byte(html.UnescapeString(m[1])), &vals); err != nil {
		t.Fatalf("hx-vals is not valid JSON: %v", err)
	}
	if vals["path"] != path {
		t.Errorf("hx-vals path = %q, want %q", vals["path"], path)
	}
}

func TestImageHandlerOnlyServesIndexed(t *testing.T) {
	db, _ := newTestDB(t)
	dir := t.TempDir()
	indexed := filepath.Join(dir, "indexed.png")
	other := filepath.Join(dir, "other.png")
	for _, p := range []string{indexed, other} {
		os.WriteFile(p, []byte("data"), 0o644)
	}
	if err := storeImageDescription(db, indexed, "x", "test", testEmbedding(0), nil); err != nil {
		t.Fatal(err)
	}

	handler := makeImageHandler(db)
	for path, want := range map[string]int{
		indexed:       http.StatusOK,
		other:         http.StatusNotFound,
		"/etc/passwd": http.StatusNotFound,
	} {
		rec := httptest.NewRecorder()
		handler(rec, httptest.NewRequest("GET", "/image/?path="+url.QueryEscape(path), nil))
		if rec.Code != want {
			t.Errorf("GET %s: status %d, want %d", path, rec.Code, want)
		}
	}
}

func TestProtonRemotePath(t *testing.T) {
	for local, want := range map[string]string{
		"/Users/x/Library/CloudStorage/ProtonDrive-x@example.com-folder/Photos/2026/a.jpg": "/my-files/Photos/2026/a.jpg",
		"/Users/x/Library/CloudStorage/ProtonDrive-x@example.com-folder/Photos/a b/c.jpg":  "/my-files/Photos/a b/c.jpg",
		"/Users/x/Pictures/a.jpg": "",
		"/Users/x/Library/CloudStorage/ProtonDrive-x@example.com-folder": "",
	} {
		got, ok := protonRemotePath(local)
		if got != want || ok != (want != "") {
			t.Errorf("protonRemotePath(%q) = %q, %v; want %q", local, got, ok, want)
		}
	}
}

func TestDownloadHandler(t *testing.T) {
	db, _ := newTestDB(t)
	dir := t.TempDir()

	// Fake CLI: "filesystem download -f replace <remote> <dir>" writes <dir>/<basename>.
	cli := filepath.Join(dir, "proton-drive")
	script := "#!/bin/sh\n" +
		"[ \"$1 $2 $3 $4\" = 'filesystem download -f replace' ] || exit 2\n" +
		"echo \"$5\" > \"$6/$(basename \"$5\")\"\n"
	if err := os.WriteFile(cli, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}

	inProton := filepath.Join(dir, "ProtonDrive-x@example.com-folder", "Photos", "a b.jpg")
	local := filepath.Join(dir, "local.jpg")
	unindexed := filepath.Join(dir, "ProtonDrive-x@example.com-folder", "Photos", "other.jpg")
	for i, p := range []string{inProton, local} {
		if err := storeImageDescription(db, p, "x", "test", testEmbedding(i), nil); err != nil {
			t.Fatal(err)
		}
	}

	get := func(handler http.HandlerFunc, path string) *httptest.ResponseRecorder {
		rec := httptest.NewRecorder()
		handler(rec, httptest.NewRequest("GET", "/download?path="+url.QueryEscape(path), nil))
		return rec
	}

	handler := makeDownloadHandler(db, cli)
	rec := get(handler, inProton)
	if rec.Code != http.StatusOK {
		t.Fatalf("status %d: %s", rec.Code, rec.Body)
	}
	if got, want := strings.TrimSpace(rec.Body.String()), "/my-files/Photos/a b.jpg"; got != want {
		t.Errorf("body = %q, want %q", got, want)
	}
	if cd := rec.Header().Get("Content-Disposition"); !strings.HasPrefix(cd, "attachment;") || !strings.Contains(cd, "a b.jpg") {
		t.Errorf("Content-Disposition = %q", cd)
	}

	for path, want := range map[string]int{
		local:         http.StatusNotFound, // indexed, but not in Proton Drive
		unindexed:     http.StatusNotFound, // in Proton Drive's folder, but not indexed
		"/etc/passwd": http.StatusNotFound,
		"":            http.StatusBadRequest,
	} {
		if rec := get(handler, path); rec.Code != want {
			t.Errorf("GET %q: status %d, want %d", path, rec.Code, want)
		}
	}

	if rec := get(makeDownloadHandler(db, filepath.Join(dir, "missing")), inProton); rec.Code != http.StatusBadGateway {
		t.Errorf("missing CLI: status %d, want %d", rec.Code, http.StatusBadGateway)
	}
}

func TestResultsShowDownloadOnlyForProton(t *testing.T) {
	rec := httptest.NewRecorder()
	renderResults(rec, []SearchResult{
		{Filename: "a.jpg", Path: "/Users/x/Library/CloudStorage/ProtonDrive-x-folder/Photos/a.jpg"},
		{Filename: "b.jpg", Path: "/Users/x/Pictures/b.jpg"},
	})
	body := rec.Body.String()
	if n := strings.Count(body, `class="download-link"`); n != 1 {
		t.Errorf("%d download links, want 1:\n%s", n, body)
	}
	if !strings.Contains(body, `href="/download?path=%2fUsers%2fx%2f`) && !strings.Contains(body, `href="/download?path=%2FUsers%2Fx%2F`) {
		t.Errorf("download href missing:\n%s", body)
	}
}

func TestCleanupDatabase(t *testing.T) {
	db, _ := newTestDB(t)
	dir := t.TempDir()
	present := filepath.Join(dir, "present.jpg")
	deleted := filepath.Join(dir, "deleted.jpg")
	unmounted := filepath.Join(dir, "Volume", "sub", "c.jpg")
	os.WriteFile(present, []byte("data"), 0o644)
	for i, p := range []string{present, deleted, unmounted} {
		if err := storeImageDescription(db, p, "x", "test", testEmbedding(i), nil); err != nil {
			t.Fatal(err)
		}
	}
	exists := func(p string) bool {
		return countRows(t, db, `SELECT COUNT(*) FROM image_descriptions WHERE path = ?`, p) == 1
	}

	// Declining keeps entries whose folder is missing.
	if err := cleanupDatabase(db, strings.NewReader("\n")); err != nil {
		t.Fatal(err)
	}
	if !exists(present) || exists(deleted) || !exists(unmounted) {
		t.Errorf("after declining: present=%v deleted=%v unmounted=%v, want true false true",
			exists(present), exists(deleted), exists(unmounted))
	}
	assertIndexesConsistent(t, db)

	if err := cleanupDatabase(db, strings.NewReader("y\n")); err != nil {
		t.Fatal(err)
	}
	if !exists(present) || exists(unmounted) {
		t.Errorf("after confirming: present=%v unmounted=%v, want true false", exists(present), exists(unmounted))
	}
	assertIndexesConsistent(t, db)
}

func TestTopmostMissingDir(t *testing.T) {
	dir := t.TempDir()
	want := filepath.Join(dir, "Volume")
	if got := topmostMissingDir(filepath.Join(want, "a", "b", "c.jpg")); got != want {
		t.Errorf("topmostMissingDir = %s, want %s", got, want)
	}
}

// fakeOllama answers chat requests with describe and embeds texts as vectors of
// the size registered for the model.
type fakeOllama struct {
	*httptest.Server
	describe   func(n int) (status int, content, doneReason string)
	dimensions map[string]int
	chats      []OllamaChatRequest
	embeds     []OllamaEmbeddingRequest
	unloads    []string
	failEmbeds bool
	onEmbed    func()
	photoDim   func(image string) int // dimension set for an image
}

func newFakeOllama(t *testing.T) *fakeOllama {
	t.Helper()
	f := &fakeOllama{
		describe:   func(int) (int, string, string) { return 200, "A dog on a beach.", "stop" },
		dimensions: map[string]int{"bge-m3": 1024, "small": 8, "other": 1024, photoModel: photoDimensions},
		photoDim:   func(string) int { return 0 },
	}
	mux := http.NewServeMux()
	mux.HandleFunc("/api/chat", func(w http.ResponseWriter, r *http.Request) {
		var req OllamaChatRequest
		json.NewDecoder(r.Body).Decode(&req)
		f.chats = append(f.chats, req)
		status, content, reason := f.describe(len(f.chats))
		w.WriteHeader(status)
		json.NewEncoder(w).Encode(OllamaChatResponse{Message: OllamaChatMessage{Content: content}, DoneReason: reason})
	})
	mux.HandleFunc("/api/generate", func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Model     string
			KeepAlive *int `json:"keep_alive"`
		}
		json.NewDecoder(r.Body).Decode(&req)
		if req.KeepAlive != nil && *req.KeepAlive == 0 {
			f.unloads = append(f.unloads, req.Model)
		}
		w.Write([]byte("{}"))
	})
	mux.HandleFunc("/api/embed", func(w http.ResponseWriter, r *http.Request) {
		var req OllamaEmbeddingRequest
		json.NewDecoder(r.Body).Decode(&req)
		f.embeds = append(f.embeds, req)
		if f.onEmbed != nil {
			f.onEmbed()
		}
		if f.failEmbeds {
			http.Error(w, "boom", 500)
			return
		}
		var resp OllamaEmbeddingResponse
		for _, in := range req.Input {
			v := make([]float32, f.dimensions[req.Model])
			switch in := in.(type) {
			case string:
				v[len(in)%len(v)] = 1
			case map[string]any:
				v[f.photoDim(in["image"].(string))] = 1
			}
			resp.Embeddings = append(resp.Embeddings, v)
		}
		json.NewEncoder(w).Encode(resp)
	})
	f.Server = httptest.NewServer(mux)
	t.Cleanup(f.Close)
	return f
}

func writeImages(t *testing.T, names ...string) string {
	t.Helper()
	dir := t.TempDir()
	for _, name := range names {
		file, err := os.Create(filepath.Join(dir, name))
		if err != nil {
			t.Fatal(err)
		}
		if err := jpeg.Encode(file, image.NewGray(image.Rect(0, 0, 4, 4)), nil); err != nil {
			t.Fatal(err)
		}
		file.Close()
	}
	return dir
}

func TestInitDatabaseMigratesLegacyIndex(t *testing.T) {
	path := filepath.Join(t.TempDir(), "legacy.db")
	db, err := sql.Open("sqlite3", path)
	if err != nil {
		t.Fatal(err)
	}
	long, short := testEmbedding(0), testEmbedding(1)
	long[0], long[1] = 20, 2 // nearly parallel to the query, but far away
	short[0], short[1] = 0.8, 0.6
	for _, stmt := range []string{
		`CREATE TABLE image_descriptions (id INTEGER PRIMARY KEY AUTOINCREMENT, filename TEXT NOT NULL,
			foldername TEXT NOT NULL, path TEXT NOT NULL UNIQUE, description TEXT NOT NULL, embedding BLOB,
			created_at DATETIME DEFAULT CURRENT_TIMESTAMP)`,
		`CREATE VIRTUAL TABLE vec_descriptions USING vec0(embedding float[1024])`,
	} {
		if _, err := db.Exec(stmt); err != nil {
			t.Fatal(err)
		}
	}
	for id, v := range map[int][]float32{1: long, 2: short} {
		blob, _ := sqlite_vec.SerializeFloat32(v)
		name := map[int]string{1: "long", 2: "short"}[id]
		if _, err := db.Exec(`INSERT INTO image_descriptions (id, filename, foldername, path, description, embedding) VALUES (?, ?, '', ?, 'x', ?)`, id, name, name, blob); err != nil {
			t.Fatal(err)
		}
		if _, err := db.Exec(`INSERT INTO vec_descriptions (rowid, embedding) VALUES (?, ?)`, id, blob); err != nil {
			t.Fatal(err)
		}
	}
	db.Close()

	for range 2 { // the second start must leave the migrated database alone
		if db, err = initDatabase(path); err != nil {
			t.Fatal(err)
		}
		defer db.Close()
		assertIndexesConsistent(t, db)
	}
	query, _ := sqlite_vec.SerializeFloat32(testEmbedding(0))
	results, err := hybridSearch(db, query, nil, "nothing", 10, "")
	if err != nil {
		t.Fatal(err)
	}
	if len(results) != 2 || results[0].Path != "long" {
		t.Errorf("results = %+v, want the vector with the smallest angle first", results)
	}
	if err := checkEmbeddingModel(db, "bge-m3:latest"); err != nil {
		t.Errorf("legacy database should be attributed to bge-m3: %v", err)
	}
	if err := checkEmbeddingModel(db, "other"); err == nil {
		t.Error("searching with another model of the same size should fail")
	}
}

func TestFTSSearch(t *testing.T) {
	db, _ := newTestDB(t)
	for i, d := range []string{
		"A black-and-white photo of a U5 platform.",
		"A white fence beside a black dog.",
		"The baker's table.",
	} {
		if err := storeImageDescription(db, string(rune('a'+i)), d, "test", testEmbedding(i), nil); err != nil {
			t.Fatal(err)
		}
	}
	tests := []struct {
		query string
		ids   []int64
		full  bool
	}{
		{"black-and-white", []int64{1}, true},
		{"U5, platform", []int64{1}, true},
		{"baker's", []int64{3}, true},
		{`"black dog"`, []int64{2}, true},
		{"baker OR dog", []int64{2, 3}, true},
		{"fence at midnight", []int64{2}, false},
		{"?!", nil, false},
		{"zebra", nil, false},
	}
	for _, tt := range tests {
		ids, full := ftsSearch(db, tt.query, 10, "")
		slices.Sort(ids)
		if !slices.Equal(ids, tt.ids) || (len(ids) > 0 && full != tt.full) {
			t.Errorf("ftsSearch(%q) = %v, %v; want %v, %v", tt.query, ids, full, tt.ids, tt.full)
		}
	}
}

func TestCleanDescription(t *testing.T) {
	tests := map[string]string{
		"A cat sits. No people, text, or landmarks are visible.": "A cat sits.",
		"A cat. There are no people visible. It is sunny.":       "A cat. It is sunny.",
		"A street. No Parking signs are visible on the wall.":    "A street. No Parking signs are visible on the wall.",
		"No people are visible.":                                 "No people are visible.",
		"  Two men on a bench. ":                                 "Two men on a bench.",
	}
	for in, want := range tests {
		if got := cleanDescription(in); got != want {
			t.Errorf("cleanDescription(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestProcessFolderRefreshResumes(t *testing.T) {
	db, _ := newTestDB(t)
	f := newFakeOllama(t)
	dir := writeImages(t, "a.jpg", "b.jpg", "c.jpg")
	run := func(model string, refresh bool) error {
		return processFolder(dir, db, "", f.URL, "bge-m3", model, false, false, refresh)
	}
	if err := run("old", false); err != nil {
		t.Fatal(err)
	}
	if len(f.chats) != 3 {
		t.Fatalf("%d images described, want 3", len(f.chats))
	}
	if c := f.chats[0]; c.Think || c.Options["num_predict"] == nil || c.Messages[0].Content != descriptionPrompt {
		t.Errorf("unexpected chat request: think=%v options=%v", c.Think, c.Options)
	}
	if n, ok := f.embeds[0].Options["num_gpu"].(float64); !ok || n != 0 {
		t.Errorf("embedding options = %v, want num_gpu 0", f.embeds[0].Options)
	}

	// Without -refresh a different model doesn't touch existing images.
	if err := run("new", false); err != nil || len(f.chats) != 3 {
		t.Fatalf("err = %v, %d chats, want 3", err, len(f.chats))
	}
	// One failure is skipped and reported; the next run only does that image.
	f.describe = func(n int) (int, string, string) {
		if n == 5 {
			return 200, "stuck stuck stuck", "length"
		}
		return 200, "A new description.", "stop"
	}
	if err := run("new", true); err == nil {
		t.Error("a failed image should be reported")
	}
	if len(f.chats) != 6 {
		t.Errorf("%d chats, want 6", len(f.chats))
	}
	if err := run("new", true); err != nil || len(f.chats) != 7 {
		t.Errorf("err = %v, %d chats, want 7", err, len(f.chats))
	}
	if n := countRows(t, db, `SELECT COUNT(*) FROM image_descriptions WHERE description = 'A new description.'`); n != 3 {
		t.Errorf("%d refreshed descriptions, want 3", n)
	}
	assertIndexesConsistent(t, db)
}

func TestProcessFolderStopsWhenServerFails(t *testing.T) {
	db, _ := newTestDB(t)
	f := newFakeOllama(t)
	f.describe = func(int) (int, string, string) { return 500, "", "" }
	dir := writeImages(t, "a.jpg", "b.jpg", "c.jpg", "d.jpg", "e.jpg")
	if err := processFolder(dir, db, "", f.URL, "bge-m3", "m", false, false, false); err == nil {
		t.Error("expected an error")
	}
	if len(f.chats) != maxConsecutiveFailures {
		t.Errorf("%d attempts, want %d", len(f.chats), maxConsecutiveFailures)
	}
}

func TestPrepareEmbeddingModelOtherSize(t *testing.T) {
	db, _ := newTestDB(t)
	f := newFakeOllama(t)
	if err := prepareEmbeddingModel(db, "small", 8); err != nil {
		t.Fatal(err)
	}
	dir := writeImages(t, "a.jpg")
	if err := processFolder(dir, db, "", f.URL, "small", "m", false, false, false); err != nil {
		t.Fatal(err)
	}
	assertIndexesConsistent(t, db)
	if err := prepareEmbeddingModel(db, "bge-m3", 1024); err == nil {
		t.Error("switching models on a filled database should require -reindex")
	}
}

func TestReindexDatabase(t *testing.T) {
	db, path := newTestDB(t)
	f := newFakeOllama(t)
	if err := prepareEmbeddingModel(db, "bge-m3", 1024); err != nil {
		t.Fatal(err)
	}
	for i := range reindexBatchSize + 1 {
		if err := storeImageDescription(db, string(rune('a'+i)), strings.Repeat("x", i+1), "test", testEmbedding(i), nil); err != nil {
			t.Fatal(err)
		}
	}
	assertModel := func(want string) {
		t.Helper()
		if got, _ := getSetting(db, settingEmbeddingModel); got != want {
			t.Errorf("embedding model = %q, want %q", got, want)
		}
		assertIndexesConsistent(t, db)
	}

	f.failEmbeds = true
	if err := reindexDatabase(db, f.URL, "small", "vision"); err == nil {
		t.Error("expected an error")
	}
	assertModel("bge-m3")
	f.failEmbeds = false

	f.onEmbed = func() {
		f.onEmbed = nil
		if err := storeImageDescription(db, "late", "late", "test", testEmbedding(0), nil); err != nil {
			t.Error(err)
		}
	}
	if err := reindexDatabase(db, f.URL, "small", "vision"); err == nil {
		t.Error("an image added during the run should be reported")
	}
	assertModel("bge-m3")

	if err := reindexDatabase(db, f.URL, "small", "vision"); err != nil {
		t.Fatal(err)
	}
	assertModel("small")
	if n := len(f.unloads); n < 2 || !slices.Equal(f.unloads[n-2:], []string{"vision", "small"}) {
		t.Errorf("unloaded %v, want the vision and embedding models before reindexing", f.unloads)
	}
	if results, err := searchImagesForWeb(db, "xxx", f.URL, "small", ""); err != nil || len(results) == 0 || results[0].Description != "xxx" {
		t.Errorf("search after reindex: %v, %v", results, err)
	}

	// The new vector size survives a restart.
	db.Close()
	var err error
	if db, err = initDatabase(path); err != nil {
		t.Fatal(err)
	}
	defer db.Close()
	assertModel("small")
}

func TestEmbeddingPrompts(t *testing.T) {
	f := newFakeOllama(t)
	f.dimensions["qwen3-embedding:0.6b"] = 1024
	if _, err := embedQuery("dogs", f.URL, "qwen3-embedding:0.6b"); err != nil {
		t.Fatal(err)
	}
	if _, err := embedQuery("dogs", f.URL, "bge-m3"); err != nil {
		t.Fatal(err)
	}
	if got := f.embeds[0].Input[0].(string); !strings.HasPrefix(got, "Instruct: ") || !strings.HasSuffix(got, "\nQuery:dogs") {
		t.Errorf("qwen3-embedding query = %q", got)
	}
	if got := f.embeds[1].Input[0]; got != "dogs" {
		t.Errorf("bge-m3 query = %q", got)
	}
}

func TestPhotoIndex(t *testing.T) {
	db, _ := newTestDB(t)
	f := newFakeOllama(t)
	dir := t.TempDir() + string(filepath.Separator)
	// The fake model maps thumbnail "n" to dimension n and a query to its length.
	f.photoDim = func(image string) int {
		return map[string]int{"MA==": 5, "MQ==": 5, "Mg==": 9}[image]
	}
	store := func(i int, name string) {
		t.Helper()
		// Descriptions point the other way: a and c are alike, b is not.
		if err := storeImageDescription(db, dir+name, "text", "test", testEmbedding(i%2), []byte(strconv.Itoa(i))); err != nil {
			t.Fatal(err)
		}
	}
	for i, name := range []string{"a/a.jpg", "b/b.jpg", "a/c.jpg"} {
		store(i, name)
	}
	similar := func(filter string) string {
		t.Helper()
		results, err := findSimilarImagesForWeb(db, dir+"a/a.jpg", filter)
		if err != nil {
			t.Fatal(err)
		}
		var names []string
		for _, r := range results {
			names = append(names, r.Filename)
		}
		return strings.Join(names, " ")
	}

	if got := similar(""); got != "c.jpg b.jpg" {
		t.Errorf("without photo index: %q, want description order", got)
	}
	if blob := embedPhotoQuery(db, "query", f.URL); blob != nil {
		t.Error("an empty photo index should not be searched")
	}
	if err := updatePhotoIndex(db, f.URL, "vision"); err != nil {
		t.Fatal(err)
	}
	if got := similar(""); got != "b.jpg c.jpg" {
		t.Errorf("with photo index: %q, want photo order", got)
	}
	if got := similar(dir + "a" + string(filepath.Separator)); got != "c.jpg" {
		t.Errorf("with path filter: %q", got)
	}

	// "123456789" maps to dimension 9, the photo of c.jpg.
	for _, filter := range []string{"", dir} {
		results, err := searchImagesForWeb(db, "123456789", f.URL, "bge-m3", filter)
		if err != nil || len(results) != 3 || results[0].Filename != "c.jpg" {
			t.Errorf("search with filter %q: %v, %v", filter, results, err)
		}
	}

	// Up to date: no requests. Replaced and deleted photos leave the index.
	n := len(f.embeds)
	if err := updatePhotoIndex(db, f.URL, "vision"); err != nil || len(f.embeds) != n {
		t.Errorf("err = %v, %d extra requests", err, len(f.embeds)-n)
	}
	store(2, "b/b.jpg")
	if err := deleteEntry(db, 3); err != nil {
		t.Fatal(err)
	}
	if n := countRows(t, db, `SELECT COUNT(*) FROM vec_photos`); n != 1 {
		t.Errorf("%d photos indexed, want 1", n)
	}
	assertIndexesConsistent(t, db)

	// Search still works when the photo model is gone.
	f.dimensions[photoModel] = 3
	if results, err := searchImagesForWeb(db, "text", f.URL, "bge-m3", ""); err != nil || len(results) != 2 {
		t.Errorf("fallback search: %v, %v", results, err)
	}
}

func TestSimilarHandlerShowsSelectedImageFirst(t *testing.T) {
	db, _ := newTestDB(t)
	dir := t.TempDir() + string(filepath.Separator)
	for i, name := range []string{"a.jpg", "b.jpg", "c.jpg"} {
		if err := storeImageDescription(db, dir+name, "text", "test", testEmbedding(i%2), []byte(strconv.Itoa(i))); err != nil {
			t.Fatal(err)
		}
	}
	form := url.Values{"path": {dir + "a.jpg"}}
	req := httptest.NewRequest(http.MethodPost, "/similar", strings.NewReader(form.Encode()))
	req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	rec := httptest.NewRecorder()
	makeSimilarHandler(db, "", "", "")(rec, req)

	body := rec.Body.String()
	if strings.Count(body, `class="result-card`) != 3 {
		t.Fatalf("want selected image plus 2 matches:\n%s", body)
	}
	if strings.Count(body, `class="result-card selected"`) != 1 || !strings.Contains(body[:strings.Index(body, "a.jpg")], `result-card selected`) {
		t.Errorf("only the selected image should be marked:\n%s", body)
	}
	first, others := strings.Index(body, "a.jpg"), strings.Index(body, "b.jpg")
	if first < 0 || others < 0 || first > others {
		t.Errorf("selected image should come first:\n%s", body)
	}
}
