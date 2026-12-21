package main

import (
	"bytes"
	"context"
	"database/sql"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"html/template"
	"image"
	"image/gif"
	"image/jpeg"
	"image/png"
	"io"
	"log"
	"math"
	"mime"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"
	"unicode"

	sqlite_vec "github.com/asg017/sqlite-vec-go-bindings/cgo"
	_ "github.com/mattn/go-sqlite3"
	"golang.org/x/image/draw"
	_ "golang.org/x/image/webp"
)

const anthropicAPIURL = "https://api.anthropic.com/v1/messages"

const anthropicModel = "claude-sonnet-4-5-20250929"

const (
	defaultVisionModel    = "qwen3.5:9b"
	defaultEmbeddingModel = "bge-m3"

	// embeddingDimensions is the vector size of a new database (bge-m3). The vec
	// table is recreated with the right size when another model is used.
	embeddingDimensions = 1024

	// photoModel embeds photos and search queries into the same vector space, so
	// photos can be searched and compared directly rather than by description.
	photoModel      = "embeddinggemma-2"
	photoDimensions = 768
)

// promptVersion is stored with every description. Bump it when descriptionPrompt
// changes so that -refresh picks up images described with the old prompt.
const promptVersion = "2"

// descriptionPrompt asks for text that is useful to search. Statements about
// absent things ("no people are visible") would match a search for "people",
// and guesses about mood or era add noise to the embedding.
const descriptionPrompt = `Describe this photograph so it can be found by searching. Write one plain paragraph of at most 120 words, without headings, lists or markdown.

Cover the main subjects and what they are doing, the setting, notable objects, clothing, weather and light, whether the photo is colour or black and white, and the framing. Use specific, common words.

Mention only things that are present. Never write that something is missing or not visible, such as "no people" or "no text". Quote text only where it is clearly readable. Name a place, person or brand only if readable text or an unmistakable landmark shows it. Do not guess the year, and do not interpret mood or meaning.`

// ollamaClient has a generous timeout: it only has to stop requests that hang.
var ollamaClient = &http.Client{Timeout: 10 * time.Minute}

type ImageDescription struct {
	Filename    string
	Foldername  string
	Path        string
	Description string
}

type SearchResult struct {
	Filename    string
	Foldername  string
	Path        string
	Description string
	Distance    float64
	Thumbnail   string // base64-encoded JPEG for data URL
	Selected    bool   // the image a similarity search started from
}

type AnthropicRequest struct {
	Model     string    `json:"model"`
	MaxTokens int       `json:"max_tokens"`
	Messages  []Message `json:"messages"`
}

type Message struct {
	Role    string        `json:"role"`
	Content []ContentItem `json:"content"`
}

type ContentItem struct {
	Type   string       `json:"type"`
	Text   string       `json:"text,omitempty"`
	Source *ImageSource `json:"source,omitempty"`
}

type ImageSource struct {
	Type      string `json:"type"`
	MediaType string `json:"media_type"`
	Data      string `json:"data"`
}

type AnthropicResponse struct {
	Content []struct {
		Text string `json:"text"`
	} `json:"content"`
}

type OllamaEmbeddingRequest struct {
	Model   string         `json:"model"`
	Input   []any          `json:"input"` // strings or imageInput
	Options map[string]any `json:"options,omitempty"`
}

// imageInput is an image in an embedding request, base64-encoded.
type imageInput struct {
	Image string `json:"image"`
}

type OllamaEmbeddingResponse struct {
	Embeddings [][]float32 `json:"embeddings"`
}

type OllamaChatMessage struct {
	Role    string   `json:"role"`
	Content string   `json:"content"`
	Images  []string `json:"images,omitempty"`
}

type OllamaChatRequest struct {
	Model    string              `json:"model"`
	Messages []OllamaChatMessage `json:"messages"`
	Stream   bool                `json:"stream"`
	Think    bool                `json:"think"`
	Options  map[string]any      `json:"options,omitempty"`
}

type OllamaChatResponse struct {
	Message    OllamaChatMessage `json:"message"`
	DoneReason string            `json:"done_reason"`
}

func main() {
	var dbPath string
	var apiKey string
	var ollamaURL string
	var embeddingModel string
	var visionModel string
	var useAnthropic bool
	var searchQuery string
	var webMode bool
	var port int
	var host string
	var similarImage string
	var reindex bool
	var cleanup bool
	var pathFilter string
	var replace bool
	var refresh bool
	var indexPhotos bool
	var protonDrive string

	// Get default database path in home directory
	homeDir, err := os.UserHomeDir()
	if err != nil {
		homeDir = "."
	}
	defaultDB := filepath.Join(homeDir, ".lensdb.db")

	flag.StringVar(&dbPath, "db", defaultDB, "Path to SQLite database file")
	flag.StringVar(&apiKey, "api-key", "", "Anthropic API key (or set ANTHROPIC_API_KEY env var, only needed with -use-anthropic)")
	flag.StringVar(&ollamaURL, "ollama-url", "", "Ollama server URL (or set OLLAMA_URL env var, default: http://localhost:11434)")
	flag.StringVar(&embeddingModel, "embedding-model", "", "Ollama embedding model (or set OLLAMA_EMBEDDING_MODEL env var, default: the model the database was indexed with, or bge-m3)")
	flag.StringVar(&visionModel, "vision-model", "", "Ollama vision model for image descriptions (or set OLLAMA_VISION_MODEL env var, default: qwen3.5:9b)")
	flag.BoolVar(&useAnthropic, "use-anthropic", false, "Use Anthropic Claude for image descriptions instead of Ollama vision model")
	flag.StringVar(&searchQuery, "search", "", "Search for images by description (semantic search)")
	flag.BoolVar(&webMode, "web", false, "Start web interface for searching images")
	flag.IntVar(&port, "port", 8080, "Port for web interface (default: 8080)")
	flag.StringVar(&host, "host", "localhost", "Interface for the web server to listen on (use 0.0.0.0 to allow access from other machines)")
	flag.StringVar(&similarImage, "similar", "", "Find images similar to the given image path")
	flag.BoolVar(&reindex, "reindex", false, "Rebuild the vector and full-text search indexes from existing descriptions")
	flag.BoolVar(&indexPhotos, "index-photos", false, "Add photos missing from the photo index, using the stored thumbnails (also done after processing a folder)")
	flag.BoolVar(&cleanup, "cleanup", false, "Remove database entries for image files that no longer exist on disk")
	flag.StringVar(&pathFilter, "path", "", "Restrict search/similar results to images within this directory path")
	flag.BoolVar(&replace, "replace", false, "Re-process and overwrite descriptions for images already in the database")
	flag.BoolVar(&refresh, "refresh", false, "Re-process only images whose description came from a different vision model or an older prompt (can be interrupted and resumed)")

	flag.StringVar(&protonDrive, "proton-drive", "", "Proton Drive CLI used by the web interface's download links (or set PROTON_DRIVE_BIN env var, default: ~/bin/proton-drive)")

	flag.Usage = func() {
		fmt.Fprintf(os.Stderr, "Usage: lensdb [flags] [image-folder]\n\n")

		fmt.Fprintf(os.Stderr, "Modes (default: process image-folder):\n")
		for _, name := range []string{"search", "similar", "web", "reindex", "index-photos", "cleanup"} {
			f := flag.Lookup(name)
			fmt.Fprintf(os.Stderr, "  -%s\t%s\n", f.Name, f.Usage)
		}

		fmt.Fprintf(os.Stderr, "\nProcess options:\n")
		for _, name := range []string{"replace", "refresh"} {
			f := flag.Lookup(name)
			fmt.Fprintf(os.Stderr, "  -%s\t%s\n", f.Name, f.Usage)
		}

		fmt.Fprintf(os.Stderr, "\nFilters (apply to search, similar, and web modes):\n")
		for _, name := range []string{"path"} {
			f := flag.Lookup(name)
			fmt.Fprintf(os.Stderr, "  -%s\t%s\n", f.Name, f.Usage)
		}

		fmt.Fprintf(os.Stderr, "\nDatabase:\n")
		for _, name := range []string{"db"} {
			f := flag.Lookup(name)
			fmt.Fprintf(os.Stderr, "  -%s\t%s\n", f.Name, f.Usage)
		}

		fmt.Fprintf(os.Stderr, "\nOllama settings:\n")
		for _, name := range []string{"ollama-url", "vision-model", "embedding-model"} {
			f := flag.Lookup(name)
			fmt.Fprintf(os.Stderr, "  -%s\t%s\n", f.Name, f.Usage)
		}

		fmt.Fprintf(os.Stderr, "\nAnthropic settings (optional alternative for image descriptions):\n")
		for _, name := range []string{"use-anthropic", "api-key"} {
			f := flag.Lookup(name)
			fmt.Fprintf(os.Stderr, "  -%s\t%s\n", f.Name, f.Usage)
		}

		fmt.Fprintf(os.Stderr, "\nWeb server:\n")
		for _, name := range []string{"host", "port", "proton-drive"} {
			f := flag.Lookup(name)
			fmt.Fprintf(os.Stderr, "  -%s\t%s\n", f.Name, f.Usage)
		}
	}

	positional := parseArgs(flag.CommandLine, os.Args[1:])

	// Normalize pathFilter to an absolute path with trailing separator so
	// strings.HasPrefix correctly scopes matches to that directory.
	if pathFilter != "" {
		if abs, err := filepath.Abs(pathFilter); err == nil {
			pathFilter = abs
		}
		if !strings.HasSuffix(pathFilter, string(filepath.Separator)) {
			pathFilter += string(filepath.Separator)
		}
	}

	if protonDrive == "" {
		protonDrive = os.Getenv("PROTON_DRIVE_BIN")
	}
	if protonDrive == "" {
		protonDrive = filepath.Join(homeDir, "bin", "proton-drive")
	}

	// Get Ollama URL from environment if not provided
	if ollamaURL == "" {
		ollamaURL = os.Getenv("OLLAMA_URL")
		if ollamaURL == "" {
			ollamaURL = "http://localhost:11434"
		}
	}

	// Get embedding model from environment if not provided; if neither is set,
	// the model recorded in the database is used (see below).
	if embeddingModel == "" {
		embeddingModel = os.Getenv("OLLAMA_EMBEDDING_MODEL")
	}

	// Get vision model from environment if not provided
	if visionModel == "" {
		visionModel = os.Getenv("OLLAMA_VISION_MODEL")
		if visionModel == "" {
			visionModel = defaultVisionModel
		}
	}

	// Initialize sqlite-vec
	sqlite_vec.Auto()

	// Initialize database
	db, err := initDatabase(dbPath)
	if err != nil {
		log.Fatalf("Failed to initialize database: %v", err)
	}
	defer db.Close()

	indexedModel, err := getSetting(db, settingEmbeddingModel)
	if err != nil {
		log.Fatalf("Failed to read database settings: %v", err)
	}
	if embeddingModel == "" {
		embeddingModel = indexedModel
		if embeddingModel == "" {
			embeddingModel = defaultEmbeddingModel
		}
	}

	// Handle web mode
	if webMode {
		// Verify Ollama API is available before starting web server
		if _, err := verifyOllamaAPI(ollamaURL, embeddingModel); err != nil {
			log.Fatalf("Error: Ollama API is not available at %s\n"+
				"Please ensure Ollama is running and the model '%s' is available.\n"+
				"Details: %v", ollamaURL, embeddingModel, err)
		}

		if err := checkEmbeddingModel(db, embeddingModel); err != nil {
			log.Fatalf("Error: %v", err)
		}

		fmt.Printf("Starting web server on http://%s\n", net.JoinHostPort(host, strconv.Itoa(port)))
		startWebServer(db, ollamaURL, embeddingModel, host, port, pathFilter, protonDrive)
		return
	}

	// Handle search mode
	if searchQuery != "" {
		// Verify Ollama API is available before searching
		if _, err := verifyOllamaAPI(ollamaURL, embeddingModel); err != nil {
			log.Fatalf("Error: Ollama API is not available at %s\n"+
				"Please ensure Ollama is running and the model '%s' is available.\n"+
				"Details: %v", ollamaURL, embeddingModel, err)
		}

		if err := checkEmbeddingModel(db, embeddingModel); err != nil {
			log.Fatalf("Error: %v", err)
		}

		err = searchImages(db, searchQuery, ollamaURL, embeddingModel, pathFilter)
		if err != nil {
			log.Fatalf("Failed to search images: %v", err)
		}
		return
	}

	// Handle similar image mode
	if similarImage != "" {
		err = findSimilarImages(db, similarImage, pathFilter)
		if err != nil {
			log.Fatalf("Failed to find similar images: %v", err)
		}
		return
	}

	// Handle reindex mode
	if reindex {
		if _, err := verifyOllamaAPI(ollamaURL, embeddingModel); err != nil {
			log.Fatalf("Error: Ollama API is not available at %s\n"+
				"Please ensure Ollama is running and the model '%s' is available.\n"+
				"Details: %v", ollamaURL, embeddingModel, err)
		}
		if err := reindexDatabase(db, ollamaURL, embeddingModel, visionModel); err != nil {
			log.Fatalf("Failed to reindex database: %v", err)
		}
		return
	}

	// Handle photo index mode
	if indexPhotos {
		if err := updatePhotoIndex(db, ollamaURL, visionModel); err != nil {
			log.Fatalf("Failed to index photos: %v", err)
		}
		return
	}

	// Handle cleanup mode
	if cleanup {
		if err := cleanupDatabase(db, os.Stdin); err != nil {
			log.Fatalf("Failed to clean up database: %v", err)
		}
		return
	}

	// Handle process mode
	if len(positional) == 0 {
		flag.Usage()
		os.Exit(2)
	}
	folderPath := positional[0]

	// Verify Ollama embedding API is available before processing
	dimensions, err := verifyOllamaAPI(ollamaURL, embeddingModel)
	if err != nil {
		log.Fatalf("Error: Ollama API is not available at %s\n"+
			"Please ensure Ollama is running and the model '%s' is available.\n"+
			"Details: %v", ollamaURL, embeddingModel, err)
	}

	if err := prepareEmbeddingModel(db, embeddingModel, dimensions); err != nil {
		log.Fatalf("Error: %v", err)
	}

	if useAnthropic {
		// Get API key from environment if not provided
		if apiKey == "" {
			apiKey = os.Getenv("ANTHROPIC_API_KEY")
			if apiKey == "" {
				log.Fatal("Please provide an API key using -api-key flag or ANTHROPIC_API_KEY environment variable")
			}
		}

		if err := verifyAnthropicAPI(apiKey); err != nil {
			log.Fatalf("Error: Anthropic API is not available.\n"+
				"Please check your API key and network connection.\n"+
				"Details: %v", err)
		}
		fmt.Println("API verification successful. Starting image processing with Anthropic Claude...")
	} else {
		fmt.Printf("Starting image processing with Ollama vision model '%s'...\n", visionModel)
	}

	// Process images in folder
	err = processFolder(folderPath, db, apiKey, ollamaURL, embeddingModel, visionModel, useAnthropic, replace, refresh)
	if photoErr := updatePhotoIndex(db, ollamaURL, visionModel); photoErr != nil {
		log.Printf("Warning: photos were not added to the photo index, so they are only found by description: %v\n"+
			"Make sure '%s' is installed (needs Ollama 0.40.4 or later), then run 'lensdb -index-photos'.", photoErr, photoModel)
	}
	if err != nil {
		log.Fatalf("Failed to process folder: %v", err)
	}

	fmt.Println("Successfully processed all images")
}

// parseArgs parses fs and returns the positional arguments. flag stops at the
// first positional argument; keep parsing so flags may also follow the image
// folder (e.g. `lensdb ~/Pictures -db custom.db`).
func parseArgs(fs *flag.FlagSet, args []string) []string {
	fs.Parse(args)
	var positional []string
	for rest := fs.Args(); len(rest) > 0; rest = fs.Args() {
		positional = append(positional, rest[0])
		fs.Parse(rest[1:])
	}
	return positional
}

func initDatabase(dbPath string) (*sql.DB, error) {
	db, err := sql.Open("sqlite3", dbPath)
	if err != nil {
		return nil, err
	}

	createTableSQL := `
	CREATE TABLE IF NOT EXISTS image_descriptions (
		id INTEGER PRIMARY KEY AUTOINCREMENT,
		filename TEXT NOT NULL,
		foldername TEXT NOT NULL,
		path TEXT NOT NULL UNIQUE,
		description TEXT NOT NULL,
		embedding BLOB,
		thumbnail BLOB,
		described_by TEXT,
		created_at DATETIME DEFAULT CURRENT_TIMESTAMP
	);
	CREATE TABLE IF NOT EXISTS settings (
		key TEXT PRIMARY KEY,
		value TEXT NOT NULL
	);
	`

	_, err = db.Exec(createTableSQL)
	if err != nil {
		return nil, err
	}

	// Migrate existing databases: add thumbnail column if missing
	_, _ = db.Exec(`ALTER TABLE image_descriptions ADD COLUMN thumbnail BLOB`)

	// Migrate existing databases: record which model wrote each description
	_, _ = db.Exec(`ALTER TABLE image_descriptions ADD COLUMN described_by TEXT`)

	if err := initVecTable(db); err != nil {
		return nil, err
	}

	// Create virtual table for photo embeddings if not exists
	_, err = db.Exec(fmt.Sprintf(
		"CREATE VIRTUAL TABLE IF NOT EXISTS vec_photos USING vec0(embedding float[%d] distance_metric=cosine)", photoDimensions))
	if err != nil {
		return nil, err
	}

	// Create FTS5 virtual table for full-text search if not exists
	createFTSSQL := `
	CREATE VIRTUAL TABLE IF NOT EXISTS fts_descriptions USING fts5(description);
	`
	_, err = db.Exec(createFTSSQL)
	if err != nil {
		return nil, err
	}

	// Migrate existing databases: populate FTS table if it is empty
	var ftsCount int
	db.QueryRow("SELECT COUNT(*) FROM fts_descriptions").Scan(&ftsCount)
	if ftsCount == 0 {
		_, _ = db.Exec(`INSERT INTO fts_descriptions(rowid, description) SELECT id, description FROM image_descriptions`)
	}

	// Remove index rows orphaned by earlier versions, whose -replace re-assigned
	// row ids without deleting the old vector entry.
	if res, err := db.Exec(`DELETE FROM vec_descriptions WHERE rowid NOT IN (SELECT id FROM image_descriptions)`); err != nil {
		log.Printf("Warning: failed to remove orphaned vector entries: %v", err)
	} else if n, _ := res.RowsAffected(); n > 0 {
		log.Printf("Removed %d orphaned vector entries.", n)
	}
	_, _ = db.Exec(`DELETE FROM vec_photos WHERE rowid NOT IN (SELECT id FROM image_descriptions)`)
	_, _ = db.Exec(`DELETE FROM fts_descriptions WHERE rowid NOT IN (SELECT id FROM image_descriptions)`)

	return db, nil
}

// vecDimensions matches the vector size in the vec_descriptions schema.
var vecDimensions = regexp.MustCompile(`float\[(\d+)\]`)

// initVecTable creates the vector index if it is missing. Indexes from earlier
// versions ranked by Euclidean distance over vectors of varying length, which
// skewed the order; they are rebuilt from the stored embeddings to use cosine.
func initVecTable(db *sql.DB) error {
	var schema string
	err := db.QueryRow("SELECT sql FROM sqlite_master WHERE type='table' AND name='vec_descriptions'").Scan(&schema)
	if err != nil && err != sql.ErrNoRows {
		return err
	}
	dimensions := embeddingDimensions
	if m := vecDimensions.FindStringSubmatch(schema); m != nil {
		dimensions, _ = strconv.Atoi(m[1])
	}

	tx, err := db.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback()

	if !strings.Contains(schema, "distance_metric=cosine") {
		if err := rebuildVecTable(tx, dimensions); err != nil {
			return err
		}
	}

	// Databases from before the model was recorded: infer it from the vector
	// size, which is all earlier versions could tell apart.
	legacyModel := map[int]string{1024: "bge-m3", 768: "nomic-embed-text"}[dimensions]
	if legacyModel != "" {
		if _, err := tx.Exec(`INSERT OR IGNORE INTO settings (key, value)
			SELECT ?, ? WHERE EXISTS (SELECT 1 FROM image_descriptions)`, settingEmbeddingModel, legacyModel); err != nil {
			return err
		}
	}
	return tx.Commit()
}

// rebuildVecTable recreates the vector index from the embeddings stored in
// image_descriptions, skipping any of a different size.
func rebuildVecTable(tx *sql.Tx, dimensions int) error {
	if _, err := tx.Exec("DROP TABLE IF EXISTS vec_descriptions"); err != nil {
		return fmt.Errorf("failed to drop vector index: %w", err)
	}
	if _, err := tx.Exec(fmt.Sprintf(
		"CREATE VIRTUAL TABLE vec_descriptions USING vec0(embedding float[%d] distance_metric=cosine)", dimensions)); err != nil {
		return fmt.Errorf("failed to create vector index: %w", err)
	}
	if _, err := tx.Exec(`INSERT INTO vec_descriptions (rowid, embedding)
		SELECT id, embedding FROM image_descriptions WHERE length(embedding) = ?`, dimensions*4); err != nil {
		return fmt.Errorf("failed to fill vector index: %w", err)
	}
	return nil
}

const settingEmbeddingModel = "embedding_model"

// getSetting returns the stored value, or "" if it isn't set.
func getSetting(db *sql.DB, key string) (string, error) {
	var value string
	err := db.QueryRow("SELECT value FROM settings WHERE key = ?", key).Scan(&value)
	if err == sql.ErrNoRows {
		return "", nil
	}
	return value, err
}

func setSetting(tx *sql.Tx, key, value string) error {
	_, err := tx.Exec(`INSERT INTO settings (key, value) VALUES (?, ?)
		ON CONFLICT(key) DO UPDATE SET value = excluded.value`, key, value)
	return err
}

// checkEmbeddingModel reports an error if the stored vectors came from another
// model. Vectors of different models can't be compared, even at the same size.
func checkEmbeddingModel(db *sql.DB, model string) error {
	indexed, err := getSetting(db, settingEmbeddingModel)
	if err != nil {
		return err
	}
	if indexed == "" || strings.TrimSuffix(indexed, ":latest") == strings.TrimSuffix(model, ":latest") {
		return nil
	}
	return fmt.Errorf("the database was indexed with embedding model '%s', not '%s'.\n"+
		"Run 'lensdb -reindex -embedding-model %s' to switch, or use '%s'", indexed, model, model, indexed)
}

// prepareEmbeddingModel sets up an empty database for the given model, or checks
// that a database with images in it uses the same one.
func prepareEmbeddingModel(db *sql.DB, model string, dimensions int) error {
	var count int
	if err := db.QueryRow("SELECT COUNT(*) FROM image_descriptions").Scan(&count); err != nil {
		return err
	}
	if count > 0 {
		return checkEmbeddingModel(db, model)
	}
	tx, err := db.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback()
	if err := rebuildVecTable(tx, dimensions); err != nil {
		return err
	}
	if err := setSetting(tx, settingEmbeddingModel, model); err != nil {
		return err
	}
	return tx.Commit()
}

// imageExistsInDB checks if an image path already has an entry in the database
func imageExistsInDB(db *sql.DB, imagePath string) (bool, error) {
	absPath, err := filepath.Abs(imagePath)
	if err != nil {
		absPath = imagePath
	}

	var count int
	query := "SELECT COUNT(*) FROM image_descriptions WHERE path = ?"
	err = db.QueryRow(query, absPath).Scan(&count)
	if err != nil {
		return false, err
	}

	return count > 0, nil
}

// embeddingPrompts holds the prefixes that models expect on search queries and
// stored texts. Models that aren't listed get the plain text.
var embeddingPrompts = map[string]struct{ query, document string }{
	"qwen3-embedding":  {query: "Instruct: Given a search query, retrieve photo descriptions that match the query\nQuery:"},
	"embeddinggemma":   {query: "task: search result | query: ", document: "title: none | text: "},
	"nomic-embed-text": {query: "search_query: ", document: "search_document: "},
}

// cpuOnly keeps the embedding model out of VRAM. On small GPUs it would evict the
// vision model and force a slow reload for every image, while embedding a single
// text on the CPU takes well under a second.
var cpuOnly = map[string]any{"num_gpu": 0}

// embedQuery generates the embedding for a search query.
func embedQuery(query, ollamaURL, model string) ([]float32, error) {
	name, _, _ := strings.Cut(model, ":")
	embeddings, err := requestEmbeddings([]any{embeddingPrompts[name].query + query}, ollamaURL, model, cpuOnly)
	if err != nil {
		return nil, err
	}
	return embeddings[0], nil
}

// embedDocuments generates embeddings for image descriptions, in order.
func embedDocuments(texts []string, ollamaURL, model string, options map[string]any) ([][]float32, error) {
	name, _, _ := strings.Cut(model, ":")
	input := make([]any, len(texts))
	for i, t := range texts {
		input[i] = embeddingPrompts[name].document + t
	}
	return requestEmbeddings(input, ollamaURL, model, options)
}

// requestEmbeddings calls the Ollama API to embed one or more texts or images
func requestEmbeddings(input []any, ollamaURL, model string, options map[string]any) ([][]float32, error) {
	var resp OllamaEmbeddingResponse
	err := postOllama(ollamaURL+"/api/embed", OllamaEmbeddingRequest{Model: model, Input: input, Options: options}, &resp)
	if err != nil {
		return nil, err
	}
	if len(resp.Embeddings) != len(input) {
		return nil, fmt.Errorf("Ollama returned %d embeddings for %d inputs", len(resp.Embeddings), len(input))
	}
	for _, e := range resp.Embeddings {
		if len(e) == 0 {
			return nil, fmt.Errorf("Ollama returned an empty embedding")
		}
	}
	return resp.Embeddings, nil
}

// freeGPU unloads the given models so that bulk embedding gets the GPU. The vision
// model fills a small GPU by itself, which makes photo embedding fail. And Ollama
// keeps using a copy loaded with cpuOnly even for requests without that option.
func freeGPU(ollamaURL string, models ...string) {
	for _, model := range models {
		// A request with keep_alive 0 and no prompt unloads without loading first.
		request := map[string]any{"model": model, "keep_alive": 0}
		// Errors don't matter: a model that isn't installed isn't loaded either.
		_ = postOllama(ollamaURL+"/api/generate", request, &struct{}{})
	}
}

// postOllama sends a JSON request to Ollama and decodes the JSON response
func postOllama(url string, request, response any) error {
	jsonData, err := json.Marshal(request)
	if err != nil {
		return err
	}
	resp, err := ollamaClient.Post(url, "application/json", bytes.NewReader(jsonData))
	if err != nil {
		return fmt.Errorf("Ollama request failed: %w", err)
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return err
	}
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("Ollama API request failed with status %d: %s", resp.StatusCode, string(body))
	}
	if err := json.Unmarshal(body, response); err != nil {
		return fmt.Errorf("failed to parse Ollama response: %w", err)
	}
	return nil
}

// verifyOllamaAPI checks that Ollama is available with the given embedding model
// and returns the size of the vectors it produces
func verifyOllamaAPI(ollamaURL, model string) (int, error) {
	embedding, err := embedQuery("test", ollamaURL, model)
	if err != nil {
		return 0, err
	}
	return len(embedding), nil
}

// verifyAnthropicAPI checks if the Anthropic API is available with the given API key
func verifyAnthropicAPI(apiKey string) error {
	// Create a minimal test request
	reqBody := AnthropicRequest{
		Model:     anthropicModel,
		MaxTokens: 1,
		Messages: []Message{
			{
				Role: "user",
				Content: []ContentItem{
					{
						Type: "text",
						Text: "Hi",
					},
				},
			},
		},
	}

	jsonData, err := json.Marshal(reqBody)
	if err != nil {
		return fmt.Errorf("failed to marshal test request: %w", err)
	}

	req, err := http.NewRequest("POST", anthropicAPIURL, bytes.NewBuffer(jsonData))
	if err != nil {
		return fmt.Errorf("failed to create test request: %w", err)
	}

	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("x-api-key", apiKey)
	req.Header.Set("anthropic-version", "2023-06-01")

	client := &http.Client{}
	resp, err := client.Do(req)
	if err != nil {
		return fmt.Errorf("cannot connect to Anthropic API: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		return fmt.Errorf("Anthropic API returned status %d: %s", resp.StatusCode, string(body))
	}

	return nil
}

// maxConsecutiveFailures stops a run when every image fails, which means the
// model or the server is the problem rather than a single damaged file.
const maxConsecutiveFailures = 3

func processFolder(folderPath string, db *sql.DB, apiKey, ollamaURL, embeddingModel, visionModel string, useAnthropic, replace, refresh bool) error {
	imageExtensions := map[string]bool{
		".jpg":  true,
		".jpeg": true,
		".png":  true,
		".gif":  true,
		".webp": true,
	}

	model := visionModel
	if useAnthropic {
		model = anthropicModel
	}
	describedBy := model + " prompt-v" + promptVersion

	processImage := func(path string) error {
		var description string
		var err error
		if useAnthropic {
			description, err = describeImage(path, apiKey)
		} else {
			description, err = describeImageWithOllama(path, ollamaURL, visionModel)
		}
		if err != nil {
			return fmt.Errorf("failed to describe image: %w", err)
		}

		embeddings, err := embedDocuments([]string{description}, ollamaURL, embeddingModel, cpuOnly)
		if err != nil {
			return fmt.Errorf("failed to generate embedding: %w", err)
		}

		thumbnail, err := generateThumbnail(path)
		if err != nil {
			log.Printf("Warning: failed to generate thumbnail for %s: %v", path, err)
		}

		if err := storeImageDescription(db, path, description, describedBy, embeddings[0], thumbnail); err != nil {
			return fmt.Errorf("failed to store description: %w", err)
		}
		return nil
	}

	failed, consecutive := 0, 0
	err := filepath.Walk(folderPath, func(path string, info os.FileInfo, err error) error {
		if err != nil {
			if path == folderPath {
				return err
			}
			log.Printf("✗ Cannot read %s: %v", path, err)
			failed++
			return nil
		}

		if info.IsDir() || !imageExtensions[strings.ToLower(filepath.Ext(path))] {
			return nil
		}

		exists, current, err := imageStatus(db, path, describedBy)
		if err != nil {
			return fmt.Errorf("failed to look up %s: %w", path, err)
		}
		if exists && !replace && !(refresh && !current) {
			fmt.Printf("⊘ Skipping (already in DB): %s\n", path)
			return nil
		}

		fmt.Printf("Processing: %s\n", path)
		if err := processImage(path); err != nil {
			log.Printf("✗ Skipped %s: %v", path, err)
			failed++
			consecutive++
			if consecutive >= maxConsecutiveFailures {
				return fmt.Errorf("stopped after %d failures in a row, last: %w", consecutive, err)
			}
			return nil
		}
		consecutive = 0
		fmt.Printf("✓ Stored description for: %s\n", path)
		return nil
	})
	if err != nil {
		return err
	}
	if failed > 0 {
		return fmt.Errorf("%d files could not be processed (see above); run the same command again to retry them", failed)
	}
	return nil
}

// imageStatus reports whether an image is in the database and whether its
// description was made by describedBy (model and prompt version).
func imageStatus(db *sql.DB, imagePath, describedBy string) (exists, current bool, err error) {
	absPath, err := filepath.Abs(imagePath)
	if err != nil {
		absPath = imagePath
	}
	var by sql.NullString
	err = db.QueryRow("SELECT described_by FROM image_descriptions WHERE path = ?", absPath).Scan(&by)
	if err == sql.ErrNoRows {
		return false, false, nil
	}
	return err == nil, by.String == describedBy, err
}

// resizeImage resizes an image so its longest side is maxSize pixels
func resizeImage(img image.Image, maxSize int) image.Image {
	bounds := img.Bounds()
	width := bounds.Dx()
	height := bounds.Dy()

	// Check if resizing is needed
	if width <= maxSize && height <= maxSize {
		return img
	}

	// Calculate new dimensions
	var newWidth, newHeight int
	if width > height {
		newWidth = maxSize
		newHeight = (height * maxSize) / width
	} else {
		newHeight = maxSize
		newWidth = (width * maxSize) / height
	}

	// Create new image and resize
	dst := image.NewRGBA(image.Rect(0, 0, newWidth, newHeight))
	draw.CatmullRom.Scale(dst, dst.Bounds(), img, img.Bounds(), draw.Over, nil)
	return dst
}

// generateThumbnail creates a 200px (longest side) JPEG thumbnail for storage
func generateThumbnail(imagePath string) ([]byte, error) {
	file, err := os.Open(imagePath)
	if err != nil {
		return nil, err
	}
	defer file.Close()

	img, _, err := image.Decode(file)
	if err != nil {
		return nil, err
	}

	img = resizeImage(img, 200)

	var buf bytes.Buffer
	if err := jpeg.Encode(&buf, img, &jpeg.Options{Quality: 80}); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

func describeImage(imagePath string, apiKey string) (string, error) {
	// Read and decode image file
	file, err := os.Open(imagePath)
	if err != nil {
		return "", err
	}
	defer file.Close()

	img, format, err := image.Decode(file)
	if err != nil {
		return "", fmt.Errorf("failed to decode image: %w", err)
	}

	// Resize image if needed (longest side = 1000px)
	img = resizeImage(img, 1000)

	// Determine media type based on original format
	ext := strings.ToLower(filepath.Ext(imagePath))
	mediaType := "image/jpeg"
	switch ext {
	case ".png":
		mediaType = "image/png"
	case ".gif":
		mediaType = "image/gif"
	case ".webp":
		mediaType = "image/webp"
	}

	// Re-encode image to bytes
	var buf bytes.Buffer
	switch format {
	case "jpeg", "jpg":
		err = jpeg.Encode(&buf, img, &jpeg.Options{Quality: 85})
	case "png":
		err = png.Encode(&buf, img)
	case "gif":
		// For GIF, convert to paletted image
		bounds := img.Bounds()
		palettedImg := image.NewPaletted(bounds, nil)
		draw.Draw(palettedImg, bounds, img, bounds.Min, draw.Src)
		err = gif.Encode(&buf, palettedImg, nil)
	default:
		// Default to JPEG for webp and others
		err = jpeg.Encode(&buf, img, &jpeg.Options{Quality: 85})
		mediaType = "image/jpeg"
	}
	if err != nil {
		return "", fmt.Errorf("failed to encode resized image: %w", err)
	}

	// Encode image to base64
	base64Image := base64.StdEncoding.EncodeToString(buf.Bytes())

	// Create API request
	reqBody := AnthropicRequest{
		Model:     anthropicModel,
		MaxTokens: 1024,
		Messages: []Message{
			{
				Role: "user",
				Content: []ContentItem{
					{
						Type: "image",
						Source: &ImageSource{
							Type:      "base64",
							MediaType: mediaType,
							Data:      base64Image,
						},
					},
					{
						Type: "text",
						Text: descriptionPrompt,
					},
				},
			},
		},
	}

	jsonData, err := json.Marshal(reqBody)
	if err != nil {
		return "", err
	}

	// Make API request
	req, err := http.NewRequest("POST", anthropicAPIURL, bytes.NewBuffer(jsonData))
	if err != nil {
		return "", err
	}

	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("x-api-key", apiKey)
	req.Header.Set("anthropic-version", "2023-06-01")

	client := &http.Client{}
	resp, err := client.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", err
	}

	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("API request failed with status %d: %s", resp.StatusCode, string(body))
	}

	// Parse response
	var apiResp AnthropicResponse
	err = json.Unmarshal(body, &apiResp)
	if err != nil {
		return "", err
	}

	if len(apiResp.Content) == 0 {
		return "", fmt.Errorf("no content in API response")
	}

	return apiResp.Content[0].Text, nil
}

// describeImageWithOllama calls the Ollama chat API with a vision model to describe an image
func describeImageWithOllama(imagePath, ollamaURL, visionModel string) (string, error) {
	// Read and decode image file
	file, err := os.Open(imagePath)
	if err != nil {
		return "", err
	}
	defer file.Close()

	img, format, err := image.Decode(file)
	if err != nil {
		return "", fmt.Errorf("failed to decode image: %w", err)
	}

	// Resize image if needed (longest side = 1000px)
	img = resizeImage(img, 1000)

	// Re-encode image to JPEG bytes (Ollama vision models accept JPEG/PNG base64)
	var buf bytes.Buffer
	switch format {
	case "png":
		err = png.Encode(&buf, img)
	default:
		err = jpeg.Encode(&buf, img, &jpeg.Options{Quality: 85})
	}
	if err != nil {
		return "", fmt.Errorf("failed to encode resized image: %w", err)
	}

	base64Image := base64.StdEncoding.EncodeToString(buf.Bytes())

	reqBody := OllamaChatRequest{
		Model:  visionModel,
		Stream: false,
		// Thinking multiplies the time per image without better descriptions.
		Think: false,
		Options: map[string]any{
			"temperature": 0.2,
			"num_ctx":     4096, // enough for one image; larger contexts cost VRAM
			"num_predict": 2048, // stops models that get stuck repeating themselves
		},
		Messages: []OllamaChatMessage{
			{
				Role:    "user",
				Content: descriptionPrompt,
				Images:  []string{base64Image},
			},
		},
	}

	var resp OllamaChatResponse
	if err := postOllama(ollamaURL+"/api/chat", reqBody, &resp); err != nil {
		return "", err
	}
	if resp.DoneReason == "length" {
		return "", fmt.Errorf("model '%s' did not finish its description within the length limit", visionModel)
	}
	description := cleanDescription(resp.Message.Content)
	if description == "" {
		return "", fmt.Errorf("no content in Ollama response")
	}
	return description, nil
}

var (
	sentenceEnd = regexp.MustCompile(`[.!?]["”’)]*\s+`)
	// absenceSentence matches "No people or text are visible." and the like. The
	// lowercase letter after "No" keeps sentences about a "No Parking" sign.
	absenceSentence = regexp.MustCompile(`^(No|There (is|are) no) [a-z].*\b(visible|present|seen|shown|discernible|legible|readable|identifiable)\b`)
)

// cleanDescription drops sentences that list what is not in the image. Models
// write them despite the prompt, and they match searches for the absent things.
func cleanDescription(text string) string {
	text = strings.TrimSpace(text)
	var kept strings.Builder
	for rest := text; rest != ""; {
		end := len(rest)
		if loc := sentenceEnd.FindStringIndex(rest); loc != nil {
			end = loc[1]
		}
		if !absenceSentence.MatchString(rest[:end]) {
			kept.WriteString(rest[:end])
		}
		rest = rest[end:]
	}
	if cleaned := strings.TrimSpace(kept.String()); cleaned != "" {
		return cleaned
	}
	return text
}

func storeImageDescription(db *sql.DB, imagePath, description, describedBy string, embedding []float32, thumbnail []byte) error {
	filename := filepath.Base(imagePath)
	foldername := filepath.Base(filepath.Dir(imagePath))
	absPath, err := filepath.Abs(imagePath)
	if err != nil {
		absPath = imagePath
	}

	// Serialize embedding for storage
	embeddingBlob, err := sqlite_vec.SerializeFloat32(embedding)
	if err != nil {
		return fmt.Errorf("failed to serialize embedding: %w", err)
	}

	// Start transaction
	tx, err := db.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback()

	// Update in place when the path is already indexed so the row id stays
	// stable; the vec and fts tables are keyed by that id.
	var rowID int64
	err = tx.QueryRow("SELECT id FROM image_descriptions WHERE path = ?", absPath).Scan(&rowID)
	switch {
	case err == sql.ErrNoRows:
		result, err := tx.Exec(`
		INSERT INTO image_descriptions (filename, foldername, path, description, described_by, embedding, thumbnail)
		VALUES (?, ?, ?, ?, ?, ?, ?)`,
			filename, foldername, absPath, description, describedBy, embeddingBlob, thumbnail)
		if err != nil {
			return err
		}
		if rowID, err = result.LastInsertId(); err != nil {
			return err
		}
	case err != nil:
		return err
	default:
		_, err = tx.Exec(`
		UPDATE image_descriptions
		SET filename = ?, foldername = ?, description = ?, described_by = ?, embedding = ?, thumbnail = ?
		WHERE id = ?`,
			filename, foldername, description, describedBy, embeddingBlob, thumbnail, rowID)
		if err != nil {
			return err
		}
	}

	// Replace vector and FTS entries (rowid must match)
	if _, err = tx.Exec("DELETE FROM vec_descriptions WHERE rowid = ?", rowID); err != nil {
		return err
	}
	if _, err = tx.Exec("INSERT INTO vec_descriptions (rowid, embedding) VALUES (?, ?)", rowID, embeddingBlob); err != nil {
		return err
	}
	// The thumbnail may have changed; updatePhotoIndex adds the photo again.
	if _, err = tx.Exec("DELETE FROM vec_photos WHERE rowid = ?", rowID); err != nil {
		return err
	}
	if _, err = tx.Exec("DELETE FROM fts_descriptions WHERE rowid = ?", rowID); err != nil {
		return err
	}
	if _, err = tx.Exec("INSERT INTO fts_descriptions(rowid, description) VALUES(?, ?)", rowID, description); err != nil {
		return err
	}

	return tx.Commit()
}

// likePrefix returns a LIKE pattern (used with ESCAPE '!') matching strings
// that start with prefix, so "_" and "%" in paths are matched literally.
func likePrefix(prefix string) string {
	return strings.NewReplacer("!", "!!", "%", "!%", "_", "!_").Replace(prefix) + "%"
}

func deserializeFloat32(data []byte) []float32 {
	n := len(data) / 4
	out := make([]float32, n)
	for i := range out {
		bits := binary.LittleEndian.Uint32(data[i*4:])
		out[i] = math.Float32frombits(bits)
	}
	return out
}

// cosineSimilarity ignores vector length, matching the metric of the vec table.
func cosineSimilarity(a, b []float32) float64 {
	if len(a) != len(b) {
		return 0
	}
	var dot, normA, normB float64
	for i := range a {
		x, y := float64(a[i]), float64(b[i])
		dot += x * y
		normA += x * x
		normB += y * y
	}
	if normA == 0 || normB == 0 {
		return 0
	}
	return dot / math.Sqrt(normA*normB)
}

// ftsSearch returns the ids of descriptions matching the query, best first, and
// whether they match all of it. The query is first used as written, so FTS5
// syntax like "exact phrase" or OR works. Ordinary text often isn't valid FTS5
// (black-and-white, what's, U5,), so it is retried with each word quoted, and
// finally with any of the words.
func ftsSearch(db *sql.DB, query string, limit int, pathFilter string) (ids []int64, full bool) {
	var words []string
	for _, w := range strings.Fields(query) {
		if strings.ContainsFunc(w, func(r rune) bool { return unicode.IsLetter(r) || unicode.IsDigit(r) }) {
			words = append(words, `"`+strings.ReplaceAll(w, `"`, "")+`"`)
		}
	}

	run := func(match string) []int64 {
		stmt := `SELECT img.id FROM fts_descriptions fts
			JOIN image_descriptions img ON fts.rowid = img.id
			WHERE fts.description MATCH ?`
		args := []any{match}
		if pathFilter != "" {
			stmt += ` AND img.path LIKE ? ESCAPE '!'`
			args = append(args, likePrefix(pathFilter))
		}
		rows, err := db.Query(stmt+` ORDER BY rank LIMIT ?`, append(args, limit)...)
		if err != nil {
			return nil
		}
		defer rows.Close()
		var ids []int64
		for rows.Next() {
			var id int64
			if err := rows.Scan(&id); err != nil {
				return nil
			}
			ids = append(ids, id)
		}
		// Syntax errors can also surface here; no ids means try the next form.
		if rows.Err() != nil {
			return nil
		}
		return ids
	}

	if ids := run(query); len(ids) > 0 {
		return ids, true
	}
	if len(words) == 0 {
		return nil, false
	}
	if ids := run(strings.Join(words, " ")); len(ids) > 0 {
		return ids, true
	}
	return run(strings.Join(words, " OR ")), false
}

// hybridSearch runs vector search and FTS, merges results with Reciprocal Rank
// Fusion (k=60), giving FTS matches ftsWeight× the vector weight so that exact
// word matches surface above purely contextual ones.
// Matches on only some of the words weigh the same as vector matches. Matches on
// the photo itself weigh most: they found the right photo far more often than
// descriptions did. photoBlob is nil when there is no photo index.
func hybridSearch(db *sql.DB, queryBlob, photoBlob []byte, ftsQuery string, limit int, pathFilter string) ([]SearchResult, error) {
	type entry struct {
		SearchResult
		id int64
	}

	const rrfK = 60.0
	const photoWeight = 3.0

	var vecEntries []entry

	if pathFilter != "" {
		// In-memory vector search scoped to the path: no k cap applies.
		// Fetch all images matching the path, rank by cosine similarity.
		queryEmbedding := deserializeFloat32(queryBlob)
		rows, err := db.Query(`
			SELECT id, filename, foldername, path, description, embedding, thumbnail
			FROM image_descriptions WHERE path LIKE ? ESCAPE '!'`,
			likePrefix(pathFilter))
		if err != nil {
			return nil, fmt.Errorf("vector search failed: %w", err)
		}
		defer rows.Close()
		type candidate struct {
			entry
			score float64
		}
		var candidates []candidate
		for rows.Next() {
			var e entry
			var embeddingBlob, thumbnailBlob []byte
			if err := rows.Scan(&e.id, &e.Filename, &e.Foldername, &e.Path, &e.Description, &embeddingBlob, &thumbnailBlob); err != nil {
				return nil, err
			}
			if len(thumbnailBlob) > 0 {
				e.Thumbnail = base64.StdEncoding.EncodeToString(thumbnailBlob)
			}
			candidates = append(candidates, candidate{entry: e, score: cosineSimilarity(queryEmbedding, deserializeFloat32(embeddingBlob))})
		}
		if err := rows.Err(); err != nil {
			return nil, err
		}
		sort.Slice(candidates, func(i, j int) bool { return candidates[i].score > candidates[j].score })
		for _, c := range candidates {
			vecEntries = append(vecEntries, c.entry)
		}
	} else {
		// Global vector search via vec0 virtual table.
		vecRows, err := db.Query(`
			SELECT img.id, img.filename, img.foldername, img.path, img.description, vec.distance, img.thumbnail
			FROM vec_descriptions vec
			INNER JOIN image_descriptions img ON vec.rowid = img.id
			WHERE vec.embedding MATCH ? AND k = ?
			ORDER BY vec.distance`,
			queryBlob, limit*5)
		if err != nil {
			return nil, fmt.Errorf("vector search failed: %w", err)
		}
		defer vecRows.Close()
		for vecRows.Next() {
			var e entry
			var thumbnailBlob []byte
			if err := vecRows.Scan(&e.id, &e.Filename, &e.Foldername, &e.Path, &e.Description, &e.Distance, &thumbnailBlob); err != nil {
				return nil, err
			}
			if len(thumbnailBlob) > 0 {
				e.Thumbnail = base64.StdEncoding.EncodeToString(thumbnailBlob)
			}
			vecEntries = append(vecEntries, e)
		}
		if err := vecRows.Err(); err != nil {
			return nil, err
		}
	}

	// --- FTS search (best-effort; without matches the vector results stand alone) ---
	ftsIDs, full := ftsSearch(db, ftsQuery, limit*5, pathFilter)
	ftsWeight := 1.0
	if full {
		ftsWeight = 2.0
	}

	// --- Reciprocal Rank Fusion ---
	type scored struct {
		entry
		score float64
	}

	scoreMap := make(map[int64]*scored)

	for rank, e := range vecEntries {
		s := 1.0 / (rrfK + float64(rank))
		cp := e
		scoreMap[e.id] = &scored{entry: cp, score: s}
	}

	add := func(id int64, s float64) {
		if existing, ok := scoreMap[id]; ok {
			existing.score += s
		} else {
			// Not among the description matches: we need the full row data
			var e entry
			var thumbnailBlob []byte
			row := db.QueryRow(`SELECT id, filename, foldername, path, description, 0.0, thumbnail FROM image_descriptions WHERE id = ?`, id)
			if err := row.Scan(&e.id, &e.Filename, &e.Foldername, &e.Path, &e.Description, &e.Distance, &thumbnailBlob); err == nil {
				if len(thumbnailBlob) > 0 {
					e.Thumbnail = base64.StdEncoding.EncodeToString(thumbnailBlob)
				}
				scoreMap[id] = &scored{entry: e, score: s}
			}
		}
	}
	for rank, id := range ftsIDs {
		add(id, ftsWeight/(rrfK+float64(rank)))
	}
	if photoBlob != nil {
		photoIDs, err := nearestPhotos(db, photoBlob, limit*5, pathFilter)
		if err != nil {
			return nil, err
		}
		for rank, id := range photoIDs {
			add(id, photoWeight/(rrfK+float64(rank)))
		}
	}

	var combined []scored
	for _, s := range scoreMap {
		combined = append(combined, *s)
	}
	sort.Slice(combined, func(i, j int) bool {
		return combined[i].score > combined[j].score
	})

	var results []SearchResult
	for _, s := range combined {
		if len(results) >= limit {
			break
		}
		results = append(results, s.SearchResult)
	}
	return results, nil
}

// searchImages performs hybrid (vector + full-text) search for images based on a query
func searchImages(db *sql.DB, query, ollamaURL, embeddingModel, pathFilter string) error {
	fmt.Printf("Searching for: %s\n\n", query)

	// Generate embedding for the query
	queryEmbedding, err := embedQuery(query, ollamaURL, embeddingModel)
	if err != nil {
		return fmt.Errorf("failed to generate query embedding: %w", err)
	}

	queryBlob, err := sqlite_vec.SerializeFloat32(queryEmbedding)
	if err != nil {
		return fmt.Errorf("failed to serialize query embedding: %w", err)
	}

	results, err := hybridSearch(db, queryBlob, embedPhotoQuery(db, query, ollamaURL), query, 10, pathFilter)
	if err != nil {
		return err
	}

	if len(results) == 0 {
		fmt.Println("No results found.")
	}
	for i, r := range results {
		fmt.Printf("Result %d:\n", i+1)
		fmt.Printf("  File: %s\n", r.Path)
		fmt.Printf("  Description: %s\n\n", r.Description)
	}
	if len(results) > 0 {
		fmt.Printf("Found %d matching images.\n", len(results))
	}

	return nil
}

// findSimilarImages performs similarity search based on an existing image's embedding
func findSimilarImages(db *sql.DB, imagePath, pathFilter string) error {
	// Convert to absolute path for DB lookup
	absPath, err := filepath.Abs(imagePath)
	if err != nil {
		return fmt.Errorf("invalid image path: %w", err)
	}

	// Query database for embedding
	var embeddingBlob []byte
	err = db.QueryRow("SELECT embedding FROM image_descriptions WHERE path = ?", absPath).Scan(&embeddingBlob)
	if err == sql.ErrNoRows {
		return fmt.Errorf("image not found in database: %s\nRun lensdb on this image first to add it to the database", absPath)
	}
	if err != nil {
		return fmt.Errorf("failed to retrieve embedding: %w", err)
	}

	// Execute vector search with source exclusion
	fmt.Printf("\nImages similar to: %s\n\n", filepath.Base(absPath))

	type simResult struct {
		SearchResult
		score float64
	}

	var simResults []simResult

	if pathFilter != "" {
		// In-memory similarity search within the filtered path — no k cap.
		sourceEmbedding := deserializeFloat32(embeddingBlob)
		rows, err := db.Query(`
			SELECT filename, foldername, path, description, embedding
			FROM image_descriptions WHERE path LIKE ? ESCAPE '!' AND path != ?`,
			likePrefix(pathFilter), absPath)
		if err != nil {
			return fmt.Errorf("failed to search for similar images: %w", err)
		}
		defer rows.Close()
		for rows.Next() {
			var r simResult
			var emb []byte
			if err := rows.Scan(&r.Filename, &r.Foldername, &r.Path, &r.Description, &emb); err != nil {
				log.Printf("Error scanning result: %v", err)
				continue
			}
			r.score = cosineSimilarity(sourceEmbedding, deserializeFloat32(emb))
			simResults = append(simResults, r)
		}
		sort.Slice(simResults, func(i, j int) bool { return simResults[i].score > simResults[j].score })
	} else {
		rows, err := db.Query(`
			SELECT img.filename, img.foldername, img.path, img.description, vec.distance
			FROM vec_descriptions vec
			INNER JOIN image_descriptions img ON vec.rowid = img.id
			WHERE vec.embedding MATCH ? AND k = 11 AND img.path != ?
			ORDER BY vec.distance`,
			embeddingBlob, absPath)
		if err != nil {
			return fmt.Errorf("failed to search for similar images: %w", err)
		}
		defer rows.Close()
		for rows.Next() {
			var r simResult
			if err := rows.Scan(&r.Filename, &r.Foldername, &r.Path, &r.Description, &r.Distance); err != nil {
				log.Printf("Error scanning result: %v", err)
				continue
			}
			simResults = append(simResults, r)
		}
	}

	if photoResults, err := similarPhotos(db, absPath, 10, pathFilter); err != nil {
		return err
	} else if photoResults != nil {
		simResults = simResults[:0]
		for _, r := range photoResults {
			simResults = append(simResults, simResult{SearchResult: r})
		}
	}

	count := 0
	for _, result := range simResults {
		if count >= 10 {
			break
		}
		fmt.Printf("File: %s\n", result.Filename)
		fmt.Printf("Folder: %s\n", result.Foldername)
		fmt.Printf("Path: %s\n", result.Path)
		fmt.Printf("Description: %s\n", result.Description)
		fmt.Printf("Distance: %.4f\n", result.Distance)
		fmt.Println("---")
		count++
	}

	if count == 0 {
		fmt.Println("No similar images found in database.")
	} else {
		fmt.Printf("\nFound %d similar images\n", count)
	}

	return nil
}

// searchImagesForWeb performs hybrid (vector + full-text) search and returns results
func searchImagesForWeb(db *sql.DB, query, ollamaURL, embeddingModel, pathFilter string) ([]SearchResult, error) {
	queryEmbedding, err := embedQuery(query, ollamaURL, embeddingModel)
	if err != nil {
		return nil, fmt.Errorf("failed to generate query embedding: %w", err)
	}

	queryBlob, err := sqlite_vec.SerializeFloat32(queryEmbedding)
	if err != nil {
		return nil, fmt.Errorf("failed to serialize query embedding: %w", err)
	}

	return hybridSearch(db, queryBlob, embedPhotoQuery(db, query, ollamaURL), query, 25, pathFilter)
}

// findSimilarImagesForWeb performs similarity search for web interface and returns results
func findSimilarImagesForWeb(db *sql.DB, imagePath, pathFilter string) ([]SearchResult, error) {
	// Convert to absolute path for DB lookup
	absPath, err := filepath.Abs(imagePath)
	if err != nil {
		return nil, fmt.Errorf("invalid image path: %w", err)
	}

	// Query database for embedding
	var embeddingBlob []byte
	err = db.QueryRow("SELECT embedding FROM image_descriptions WHERE path = ?", absPath).Scan(&embeddingBlob)
	if err == sql.ErrNoRows {
		return nil, fmt.Errorf("image not found in database")
	}
	if err != nil {
		return nil, fmt.Errorf("failed to retrieve embedding: %w", err)
	}

	if results, err := similarPhotos(db, absPath, 25, pathFilter); err != nil || results != nil {
		return results, err
	}

	type webSimResult struct {
		SearchResult
		score float64
	}

	var simResults []webSimResult

	if pathFilter != "" {
		// In-memory similarity search within the filtered path — no k cap.
		sourceEmbedding := deserializeFloat32(embeddingBlob)
		rows, err := db.Query(`
			SELECT filename, foldername, path, description, embedding, thumbnail
			FROM image_descriptions WHERE path LIKE ? ESCAPE '!' AND path != ?`,
			likePrefix(pathFilter), absPath)
		if err != nil {
			return nil, fmt.Errorf("failed to search for similar images: %w", err)
		}
		defer rows.Close()
		for rows.Next() {
			var r webSimResult
			var emb, thumbnailBlob []byte
			if err := rows.Scan(&r.Filename, &r.Foldername, &r.Path, &r.Description, &emb, &thumbnailBlob); err != nil {
				log.Printf("Error scanning result: %v", err)
				continue
			}
			r.score = cosineSimilarity(sourceEmbedding, deserializeFloat32(emb))
			if len(thumbnailBlob) > 0 {
				r.Thumbnail = base64.StdEncoding.EncodeToString(thumbnailBlob)
			}
			simResults = append(simResults, r)
		}
		sort.Slice(simResults, func(i, j int) bool { return simResults[i].score > simResults[j].score })
	} else {
		rows, err := db.Query(`
			SELECT img.filename, img.foldername, img.path, img.description, vec.distance, img.thumbnail
			FROM vec_descriptions vec
			INNER JOIN image_descriptions img ON vec.rowid = img.id
			WHERE vec.embedding MATCH ? AND k = 26 AND img.path != ?
			ORDER BY vec.distance`,
			embeddingBlob, absPath)
		if err != nil {
			return nil, fmt.Errorf("failed to search for similar images: %w", err)
		}
		defer rows.Close()
		for rows.Next() {
			var r webSimResult
			var thumbnailBlob []byte
			if err := rows.Scan(&r.Filename, &r.Foldername, &r.Path, &r.Description, &r.Distance, &thumbnailBlob); err != nil {
				log.Printf("Error scanning result: %v", err)
				continue
			}
			if len(thumbnailBlob) > 0 {
				r.Thumbnail = base64.StdEncoding.EncodeToString(thumbnailBlob)
			}
			simResults = append(simResults, r)
		}
	}

	var results []SearchResult
	for _, r := range simResults {
		results = append(results, r.SearchResult)
	}
	return results, nil
}

// loadSearchResult returns the indexed image at absPath as a search result.
func loadSearchResult(db *sql.DB, absPath string) (SearchResult, error) {
	var r SearchResult
	var thumbnail []byte
	err := db.QueryRow(`SELECT filename, foldername, path, description, thumbnail
		FROM image_descriptions WHERE path = ?`, absPath).
		Scan(&r.Filename, &r.Foldername, &r.Path, &r.Description, &thumbnail)
	if err != nil {
		return r, err
	}
	if len(thumbnail) > 0 {
		r.Thumbnail = base64.StdEncoding.EncodeToString(thumbnail)
	}
	return r, nil
}

// nearestPhotos returns the ids of the photos closest to a photoModel embedding.
func nearestPhotos(db *sql.DB, blob []byte, limit int, pathFilter string) ([]int64, error) {
	query, args := `SELECT rowid FROM vec_photos WHERE embedding MATCH ? AND k = ? ORDER BY distance`, []any{blob, limit}
	if pathFilter != "" {
		// Scan the folder; filtering the k nearest could leave too few results.
		query = `SELECT v.rowid FROM vec_photos v JOIN image_descriptions img ON img.id = v.rowid
			WHERE img.path LIKE ? ESCAPE '!' ORDER BY vec_distance_cosine(v.embedding, ?) LIMIT ?`
		args = []any{likePrefix(pathFilter), blob, limit}
	}
	rows, err := db.Query(query, args...)
	if err != nil {
		return nil, fmt.Errorf("photo search failed: %w", err)
	}
	defer rows.Close()
	var ids []int64
	for rows.Next() {
		var id int64
		if err := rows.Scan(&id); err != nil {
			return nil, err
		}
		ids = append(ids, id)
	}
	return ids, rows.Err()
}

// similarPhotos finds photos that look like an indexed one. It returns nil if
// that photo isn't in the photo index, so callers can compare descriptions.
func similarPhotos(db *sql.DB, absPath string, limit int, pathFilter string) ([]SearchResult, error) {
	var sourceID int64
	var blob []byte
	err := db.QueryRow(`SELECT v.rowid, v.embedding FROM vec_photos v
		WHERE v.rowid = (SELECT id FROM image_descriptions WHERE path = ?)`, absPath).Scan(&sourceID, &blob)
	if err == sql.ErrNoRows {
		return nil, nil
	}
	if err != nil {
		return nil, fmt.Errorf("failed to read photo index: %w", err)
	}
	ids, err := nearestPhotos(db, blob, limit+1, pathFilter)
	if err != nil {
		return nil, err
	}

	results := []SearchResult{}
	for _, id := range ids {
		if id == sourceID || len(results) == limit {
			continue
		}
		var r SearchResult
		var thumbnail []byte
		err := db.QueryRow(`SELECT img.filename, img.foldername, img.path, img.description, img.thumbnail,
			vec_distance_cosine(v.embedding, ?)
			FROM image_descriptions img JOIN vec_photos v ON v.rowid = img.id WHERE img.id = ?`, blob, id).
			Scan(&r.Filename, &r.Foldername, &r.Path, &r.Description, &thumbnail, &r.Distance)
		if err != nil {
			return nil, err
		}
		r.Thumbnail = base64.StdEncoding.EncodeToString(thumbnail)
		results = append(results, r)
	}
	return results, nil
}

// embedPhotoQuery embeds a search query for the photo index. It returns nil if
// the index is empty or the model is unavailable; search then uses descriptions.
func embedPhotoQuery(db *sql.DB, query, ollamaURL string) []byte {
	var indexed bool
	if err := db.QueryRow("SELECT EXISTS (SELECT 1 FROM vec_photos)").Scan(&indexed); err != nil || !indexed {
		return nil
	}
	embedding, err := embedQuery(query, ollamaURL, photoModel)
	if err == nil && len(embedding) != photoDimensions {
		err = fmt.Errorf("got %d dimensions, want %d", len(embedding), photoDimensions)
	}
	if err != nil {
		log.Printf("Warning: searching descriptions only, '%s' failed: %v", photoModel, err)
		return nil
	}
	blob, err := sqlite_vec.SerializeFloat32(embedding)
	if err != nil {
		return nil
	}
	return blob
}

// updatePhotoIndex embeds every photo that isn't in the photo index yet. It uses
// the stored thumbnails, so the original files are not read. Each batch is saved,
// so an interrupted run continues where it stopped.
func updatePhotoIndex(db *sql.DB, ollamaURL, visionModel string) error {
	rows, err := db.Query(`SELECT id FROM image_descriptions
		WHERE length(thumbnail) > 0 AND id NOT IN (SELECT rowid FROM vec_photos) ORDER BY id`)
	if err != nil {
		return err
	}
	defer rows.Close()
	var ids []int64
	for rows.Next() {
		var id int64
		if err := rows.Scan(&id); err != nil {
			return err
		}
		ids = append(ids, id)
	}
	if err := rows.Err(); err != nil {
		return err
	}
	if len(ids) == 0 {
		fmt.Println("Photo index is up to date.")
		return nil
	}

	freeGPU(ollamaURL, visionModel, photoModel)
	fmt.Printf("Adding %d photos to the photo index...\n", len(ids))
	for start := 0; start < len(ids); start += reindexBatchSize {
		batch := ids[start:min(start+reindexBatchSize, len(ids))]
		if err := indexPhotoBatch(db, ollamaURL, batch); err != nil {
			fmt.Println()
			return err
		}
		fmt.Printf("\r[%d/%d] photos", start+len(batch), len(ids))
	}
	fmt.Println()
	return nil
}

func indexPhotoBatch(db *sql.DB, ollamaURL string, ids []int64) error {
	input := make([]any, len(ids))
	thumbnails := make([][]byte, len(ids))
	for i, id := range ids {
		if err := db.QueryRow("SELECT thumbnail FROM image_descriptions WHERE id = ?", id).Scan(&thumbnails[i]); err != nil {
			return err
		}
		input[i] = imageInput{Image: base64.StdEncoding.EncodeToString(thumbnails[i])}
	}
	embeddings, err := requestEmbeddings(input, ollamaURL, photoModel, nil)
	if err != nil {
		return err
	}

	tx, err := db.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback()
	for i, id := range ids {
		blob, err := sqlite_vec.SerializeFloat32(embeddings[i])
		if err != nil {
			return err
		}
		if _, err := tx.Exec("DELETE FROM vec_photos WHERE rowid = ?", id); err != nil {
			return err
		}
		// Leaves out photos that were removed or replaced in the meantime.
		if _, err := tx.Exec(`INSERT INTO vec_photos (rowid, embedding)
			SELECT id, ? FROM image_descriptions WHERE id = ? AND thumbnail = ?`, blob, id, thumbnails[i]); err != nil {
			return err
		}
	}
	return tx.Commit()
}

// cleanupDatabase removes rows from image_descriptions (and the associated vec/fts rows)
// where the file no longer exists on disk.
func cleanupDatabase(db *sql.DB, confirm io.Reader) error {
	rows, err := db.Query(`SELECT id, path FROM image_descriptions ORDER BY id`)
	if err != nil {
		return fmt.Errorf("querying paths: %w", err)
	}
	type entry struct {
		id   int64
		path string
	}
	var entries []entry
	for rows.Next() {
		var e entry
		if err := rows.Scan(&e.id, &e.path); err != nil {
			rows.Close()
			return fmt.Errorf("scanning row: %w", err)
		}
		entries = append(entries, e)
	}
	rows.Close()
	if err := rows.Err(); err != nil {
		return fmt.Errorf("iterating rows: %w", err)
	}

	total := len(entries)
	if total == 0 {
		fmt.Println("Database is empty – nothing to clean up.")
		return nil
	}
	fmt.Printf("Checking %d entries...\n", total)

	// Files missing from a folder that still exists were deleted and are removed
	// right away. Entries whose whole folder is gone usually mean an unmounted
	// drive, so those are only removed after confirmation.
	removed := 0
	var inMissingDirs []entry
	missingDirs := make(map[string]int)
	for i, e := range entries {
		fmt.Printf("\r[%d/%d] checking...", i+1, total)
		_, err := os.Stat(e.path)
		if err == nil {
			continue
		}
		if !os.IsNotExist(err) {
			fmt.Println()
			log.Printf("Skipping %s: %v", e.path, err)
			continue
		}
		if _, err := os.Stat(filepath.Dir(e.path)); err != nil {
			inMissingDirs = append(inMissingDirs, e)
			missingDirs[topmostMissingDir(e.path)]++
			continue
		}
		if err := deleteEntry(db, e.id); err != nil {
			fmt.Println()
			log.Printf("Failed to delete row %d (%s): %v", e.id, e.path, err)
			continue
		}
		fmt.Printf("\r✗ Removed: %s\n", e.path)
		removed++
	}
	fmt.Println()

	if len(inMissingDirs) > 0 {
		dirs := make([]string, 0, len(missingDirs))
		for d := range missingDirs {
			dirs = append(dirs, d)
		}
		sort.Strings(dirs)
		fmt.Printf("%d entries are in folders that no longer exist:\n", len(inMissingDirs))
		for _, d := range dirs {
			fmt.Printf("  %s (%d entries)\n", d, missingDirs[d])
		}
		fmt.Print("If these are on a drive that isn't mounted, answer no. Remove them? [y/N] ")
		var answer string
		fmt.Fscanln(confirm, &answer)
		if strings.EqualFold(answer, "y") || strings.EqualFold(answer, "yes") {
			for _, e := range inMissingDirs {
				if err := deleteEntry(db, e.id); err != nil {
					log.Printf("Failed to delete row %d (%s): %v", e.id, e.path, err)
					continue
				}
				fmt.Printf("✗ Removed: %s\n", e.path)
				removed++
			}
		} else {
			fmt.Println("Kept entries in missing folders.")
		}
	}

	fmt.Printf("Cleanup complete: removed %d of %d entries.\n", removed, total)
	return nil
}

// topmostMissingDir returns the highest ancestor directory of path that doesn't
// exist, e.g. /Volumes/Photos when that drive isn't mounted.
func topmostMissingDir(path string) string {
	missing := filepath.Dir(path)
	for {
		parent := filepath.Dir(missing)
		if parent == missing {
			return missing
		}
		if _, err := os.Stat(parent); err == nil {
			return missing
		}
		missing = parent
	}
}

// deleteEntry removes an image row and its vector and FTS entries atomically.
func deleteEntry(db *sql.DB, id int64) error {
	tx, err := db.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback()
	for _, q := range []string{
		`DELETE FROM image_descriptions WHERE id = ?`,
		`DELETE FROM vec_descriptions WHERE rowid = ?`,
		`DELETE FROM vec_photos WHERE rowid = ?`,
		`DELETE FROM fts_descriptions WHERE rowid = ?`,
	} {
		if _, err := tx.Exec(q, id); err != nil {
			return err
		}
	}
	return tx.Commit()
}

// reindexBatchSize is the number of descriptions embedded per request.
const reindexBatchSize = 16

// reindexDatabase regenerates the embeddings of all descriptions and rebuilds the
// vector and full-text indexes. Nothing is written until every embedding is
// ready, so a failed or interrupted run leaves the existing indexes usable.
func reindexDatabase(db *sql.DB, ollamaURL, embeddingModel, visionModel string) error {
	type entry struct {
		id          int64
		description string
	}
	rows, err := db.Query("SELECT id, description FROM image_descriptions ORDER BY id")
	if err != nil {
		return fmt.Errorf("failed to query descriptions: %w", err)
	}
	defer rows.Close()
	var entries []entry
	for rows.Next() {
		var e entry
		if err := rows.Scan(&e.id, &e.description); err != nil {
			return fmt.Errorf("failed to scan row: %w", err)
		}
		entries = append(entries, e)
	}
	if err := rows.Err(); err != nil {
		return fmt.Errorf("row iteration error: %w", err)
	}

	total := len(entries)
	if total == 0 {
		fmt.Println("Database is empty – nothing to reindex.")
		return nil
	}
	fmt.Printf("Reindexing %d entries with '%s'...\n", total, embeddingModel)

	freeGPU(ollamaURL, visionModel, embeddingModel)
	embeddings := make([][]float32, 0, total)
	for start := 0; start < total; start += reindexBatchSize {
		batch := entries[start:min(start+reindexBatchSize, total)]
		texts := make([]string, len(batch))
		for i, e := range batch {
			texts[i] = e.description
		}
		result, err := embedDocuments(texts, ollamaURL, embeddingModel, nil)
		if err != nil {
			fmt.Println()
			return fmt.Errorf("failed to generate embeddings, existing indexes were kept: %w", err)
		}
		embeddings = append(embeddings, result...)
		fmt.Printf("\r[%d/%d] embedded", len(embeddings), total)
	}
	fmt.Println()

	tx, err := db.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback()

	var updated int64
	for i, e := range entries {
		blob, err := sqlite_vec.SerializeFloat32(embeddings[i])
		if err != nil {
			return fmt.Errorf("failed to serialize embedding: %w", err)
		}
		result, err := tx.Exec("UPDATE image_descriptions SET embedding = ? WHERE id = ? AND description = ?", blob, e.id, e.description)
		if err != nil {
			return fmt.Errorf("failed to update embedding: %w", err)
		}
		n, err := result.RowsAffected()
		if err != nil {
			return err
		}
		updated += n
	}
	// Images added or described anew in the meantime still have a vector from the
	// previous model, which must not end up in the same index.
	var count int64
	if err := tx.QueryRow("SELECT COUNT(*) FROM image_descriptions").Scan(&count); err != nil {
		return err
	}
	if count != updated {
		return fmt.Errorf("images were added or changed while reindexing, existing indexes were kept; run -reindex again")
	}
	if err := rebuildVecTable(tx, len(embeddings[0])); err != nil {
		return err
	}
	if _, err := tx.Exec("DELETE FROM fts_descriptions"); err != nil {
		return fmt.Errorf("failed to clear full-text index: %w", err)
	}
	if _, err := tx.Exec("INSERT INTO fts_descriptions (rowid, description) SELECT id, description FROM image_descriptions"); err != nil {
		return fmt.Errorf("failed to rebuild full-text index: %w", err)
	}
	if err := setSetting(tx, settingEmbeddingModel, embeddingModel); err != nil {
		return err
	}
	if err := tx.Commit(); err != nil {
		return err
	}

	fmt.Printf("Reindex complete: %d entries.\n", total)
	return nil
}

// startWebServer starts the HTTP server for web interface
func startWebServer(db *sql.DB, ollamaURL, embeddingModel, host string, port int, pathFilter, protonDrive string) {
	http.HandleFunc("/", handleIndex)
	http.HandleFunc("/search", makeSearchHandler(db, ollamaURL, embeddingModel, pathFilter))
	http.HandleFunc("/similar", makeSimilarHandler(db, ollamaURL, embeddingModel, pathFilter))
	http.HandleFunc("/image/", makeImageHandler(db))
	http.HandleFunc("/download", makeDownloadHandler(db, protonDrive))

	log.Fatal(http.ListenAndServe(net.JoinHostPort(host, strconv.Itoa(port)), nil))
}

// handleIndex serves the main HTML page
func handleIndex(w http.ResponseWriter, r *http.Request) {
	tmpl := `<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>LensDB - Image Search</title>
    <script src="https://unpkg.com/htmx.org@1.9.10"></script>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
            line-height: 1.6;
            color: #333;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        .container {
            max-width: 1200px;
            margin: 0 auto;
        }
        .header {
            text-align: center;
            color: white;
            margin-bottom: 40px;
        }
        .header h1 {
            font-size: 3em;
            margin-bottom: 10px;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        }
        .header p {
            font-size: 1.2em;
            opacity: 0.9;
        }
        .search-box {
            background: white;
            border-radius: 12px;
            padding: 30px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
            margin-bottom: 30px;
        }
        .search-form {
            display: flex;
            gap: 10px;
        }
        .search-input {
            flex: 1;
            padding: 15px 20px;
            border: 2px solid #e0e0e0;
            border-radius: 8px;
            font-size: 16px;
            transition: border-color 0.3s;
        }
        .search-input:focus {
            outline: none;
            border-color: #667eea;
        }
        .search-button {
            padding: 15px 30px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            border-radius: 8px;
            font-size: 16px;
            font-weight: 600;
            cursor: pointer;
            transition: transform 0.2s;
        }
        .search-button:hover {
            transform: translateY(-2px);
        }
        .search-button:active {
            transform: translateY(0);
        }
        .loading {
            text-align: center;
            padding: 40px;
            color: white;
            font-size: 1.2em;
        }
        .results {
            display: flex;
            flex-direction: column;
            gap: 10px;
        }
        .result-card {
            background: white;
            border-radius: 12px;
            overflow: hidden;
            box-shadow: 0 5px 15px rgba(0,0,0,0.2);
            display: flex;
            flex-direction: row;
            align-items: flex-start;
        }
        .result-card.selected {
            border: 4px solid #ffb703;
        }
        .result-image {
            display: block;
            flex-shrink: 0;
            margin: 8px;
            border: 4px solid white;
            outline: 1px solid #ccc;
        }
        .result-content {
            padding: 15px 20px;
        }
        .result-filename {
            font-weight: 600;
            margin-bottom: 5px;
            color: #667eea;
            font-size: 1.1em;
        }
        .result-path {
            font-size: 0.85em;
            color: #888;
            margin-bottom: 10px;
            word-break: break-all;
        }
        .result-description {
            color: #555;
            line-height: 1.5;
            margin-bottom: 10px;
        }
        .no-results {
            background: white;
            border-radius: 12px;
            padding: 40px;
            text-align: center;
            color: #888;
            box-shadow: 0 5px 15px rgba(0,0,0,0.2);
        }
        .htmx-indicator {
            display: none;
        }
        .htmx-request .htmx-indicator {
            display: inline;
        }
        .htmx-request.search-button {
            opacity: 0.7;
        }
        .download-link {
            display: inline-block;
            padding: 5px 15px;
            border: 1px solid #667eea;
            border-radius: 15px;
            color: #667eea;
            font-size: 0.85em;
            font-weight: 600;
            text-decoration: none;
        }
        .download-link:hover {
            background: #667eea;
            color: white;
        }
        .similar-button {
            margin-left: 10px;
            padding: 5px 15px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            border-radius: 15px;
            font-size: 0.85em;
            font-weight: 600;
            cursor: pointer;
            transition: transform 0.2s;
        }
        .similar-button:hover {
            transform: scale(1.05);
        }
        .similar-button:active {
            transform: scale(0.95);
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🔍 LensDB</h1>
            <p>Semantic Image Search</p>
        </div>

        <div class="search-box">
            <form class="search-form" hx-post="/search" hx-target="#results" hx-indicator="#loading">
                <input
                    type="text"
                    name="query"
                    class="search-input"
                    placeholder="Describe what you're looking for..."
                    required
                    autofocus
                >
                <button type="submit" class="search-button">
                    <span class="htmx-indicator">⏳</span>
                    <span>Search</span>
                </button>
            </form>
        </div>

        <div id="results">
            <div class="no-results">
                Enter a search query to find images
            </div>
        </div>
    </div>
</body>
</html>`

	w.Header().Set("Content-Type", "text/html")
	fmt.Fprint(w, tmpl)
}

// makeSearchHandler creates a search handler with database and config
func makeSearchHandler(db *sql.DB, ollamaURL, embeddingModel, pathFilter string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
			return
		}

		query := r.FormValue("query")
		if query == "" {
			http.Error(w, "Query parameter required", http.StatusBadRequest)
			return
		}

		results, err := searchImagesForWeb(db, query, ollamaURL, embeddingModel, pathFilter)
		if err != nil {
			log.Printf("Search error: %v", err)
			renderMessage(w, "Error: "+err.Error())
			return
		}

		if len(results) == 0 {
			renderMessage(w, "No results found. Try a different query.")
			return
		}

		renderResults(w, results)
	}
}

// makeSimilarHandler creates a handler for finding similar images
func makeSimilarHandler(db *sql.DB, ollamaURL, embeddingModel, pathFilter string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
			return
		}

		imagePath := r.FormValue("path")
		if imagePath == "" {
			http.Error(w, "Path parameter required", http.StatusBadRequest)
			return
		}

		results, err := findSimilarImagesForWeb(db, imagePath, pathFilter)
		if err != nil {
			log.Printf("Similar search error: %v", err)
			if err.Error() == "image not found in database" {
				renderMessage(w, "This image is not in the database.")
			} else {
				renderMessage(w, "Error: "+err.Error())
			}
			return
		}

		if len(results) == 0 {
			renderMessage(w, "No similar images found.")
			return
		}

		// Show the selected image first, so the matches have a reference.
		if absPath, err := filepath.Abs(imagePath); err == nil {
			if selected, err := loadSearchResult(db, absPath); err == nil {
				selected.Selected = true
				results = append([]SearchResult{selected}, results...)
			}
		}

		renderResults(w, results)
	}
}

// resultsTemplate renders search/similar results. html/template escapes every
// value for its context, so filenames containing quotes can't break the markup.
var resultsTemplate = template.Must(template.New("results").Parse(`<div class="results">
{{- range .}}
	<div class="result-card{{if .Selected}} selected{{end}}">
		<img src="{{.ImgSrc}}" alt="{{.Filename}}" class="result-image" loading="lazy">
		<div class="result-content">
			<div class="result-filename">{{.Filename}}</div>
			<div class="result-path">{{.Path}}</div>
			<div class="result-description">{{.Description}}</div>
			<div>
				{{- if .DownloadHref}}
				<a class="download-link" href="{{.DownloadHref}}">Download</a>
				{{- end}}
				<button class="similar-button" hx-post="/similar" hx-target="#results" hx-vals="{{.Vals}}">Find Similar</button>
			</div>
		</div>
	</div>
{{- end}}
</div>`))

var messageTemplate = template.Must(template.New("message").Parse(`<div class="no-results">{{.}}</div>`))

func renderResults(w http.ResponseWriter, results []SearchResult) {
	type view struct {
		SearchResult
		ImgSrc template.URL
		Vals   string
		// DownloadHref is empty for files that don't live in Proton Drive.
		DownloadHref template.URL
	}
	views := make([]view, 0, len(results))
	for _, r := range results {
		imgSrc := "/image/?path=" + url.QueryEscape(r.Path)
		if r.Thumbnail != "" {
			imgSrc = "data:image/jpeg;base64," + r.Thumbnail
		}
		vals, _ := json.Marshal(map[string]string{"path": r.Path})
		var downloadHref template.URL
		if _, ok := protonRemotePath(r.Path); ok {
			downloadHref = template.URL("/download?path=" + url.QueryEscape(r.Path))
		}
		views = append(views, view{SearchResult: r, ImgSrc: template.URL(imgSrc), Vals: string(vals), DownloadHref: downloadHref})
	}
	w.Header().Set("Content-Type", "text/html")
	if err := resultsTemplate.Execute(w, views); err != nil {
		log.Printf("Render error: %v", err)
	}
}

func renderMessage(w http.ResponseWriter, msg string) {
	w.Header().Set("Content-Type", "text/html")
	if err := messageTemplate.Execute(w, msg); err != nil {
		log.Printf("Render error: %v", err)
	}
}

// makeImageHandler creates a handler that serves indexed image files. Only paths
// present in the database are served, so the endpoint can't read arbitrary files.
func makeImageHandler(db *sql.DB) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		imagePath := r.URL.Query().Get("path")
		if imagePath == "" {
			http.Error(w, "Path parameter required", http.StatusBadRequest)
			return
		}

		exists, err := imageExistsInDB(db, imagePath)
		if err != nil {
			http.Error(w, "Database error", http.StatusInternalServerError)
			return
		}
		if !exists {
			http.Error(w, "Image not found", http.StatusNotFound)
			return
		}

		// Check if file exists
		if _, err := os.Stat(imagePath); os.IsNotExist(err) {
			http.Error(w, "Image not found", http.StatusNotFound)
			return
		}

		// Determine content type based on extension
		ext := strings.ToLower(filepath.Ext(imagePath))
		contentType := "image/jpeg"
		switch ext {
		case ".png":
			contentType = "image/png"
		case ".gif":
			contentType = "image/gif"
		case ".webp":
			contentType = "image/webp"
		}

		w.Header().Set("Content-Type", contentType)
		http.ServeFile(w, r, imagePath)
	}
}

// protonDriveFolder matches the local sync folder of the Proton Drive app,
// e.g. ~/Library/CloudStorage/ProtonDrive-name@example.com-folder.
var protonDriveFolder = regexp.MustCompile(`^.*/ProtonDrive-[^/]+-folder/(.+)$`)

// protonRemotePath maps a file inside the local Proton Drive folder to its path
// in Proton Drive, as the proton-drive CLI addresses it.
func protonRemotePath(localPath string) (string, bool) {
	m := protonDriveFolder.FindStringSubmatch(filepath.Clean(localPath))
	if m == nil {
		return "", false
	}
	return "/my-files/" + m[1], true
}

// makeDownloadHandler creates a handler that fetches an indexed image from
// Proton Drive with the proton-drive CLI and serves it as an attachment. Like
// the image handler it only serves paths present in the database.
func makeDownloadHandler(db *sql.DB, protonDrive string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		imagePath := r.URL.Query().Get("path")
		if imagePath == "" {
			http.Error(w, "Path parameter required", http.StatusBadRequest)
			return
		}

		exists, err := imageExistsInDB(db, imagePath)
		if err != nil {
			http.Error(w, "Database error", http.StatusInternalServerError)
			return
		}
		if !exists {
			http.Error(w, "Image not found", http.StatusNotFound)
			return
		}

		remotePath, ok := protonRemotePath(imagePath)
		if !ok {
			http.Error(w, "Image is not in Proton Drive", http.StatusNotFound)
			return
		}

		dir, err := os.MkdirTemp("", "lensdb-download-")
		if err != nil {
			http.Error(w, "Could not create temporary folder", http.StatusInternalServerError)
			return
		}
		defer os.RemoveAll(dir)

		ctx, cancel := context.WithTimeout(r.Context(), 10*time.Minute)
		defer cancel()
		cmd := exec.CommandContext(ctx, protonDrive, "filesystem", "download", "-f", "remove", remotePath, dir)
		if out, err := cmd.CombinedOutput(); err != nil {
			log.Printf("Proton Drive download of %s failed: %v: %s", remotePath, err, strings.TrimSpace(string(out)))
			http.Error(w, "Download from Proton Drive failed (is the proton-drive CLI installed and logged in? See the server log)", http.StatusBadGateway)
			return
		}

		name := filepath.Base(imagePath)
		f, err := os.Open(filepath.Join(dir, name))
		if err != nil {
			log.Printf("Proton Drive download of %s produced no file: %v", remotePath, err)
			http.Error(w, "Download from Proton Drive failed", http.StatusBadGateway)
			return
		}
		defer f.Close()
		info, err := f.Stat()
		if err != nil {
			http.Error(w, "Download from Proton Drive failed", http.StatusBadGateway)
			return
		}

		w.Header().Set("Content-Disposition", mime.FormatMediaType("attachment", map[string]string{"filename": name}))
		http.ServeContent(w, r, name, info.ModTime(), f)
	}
}
