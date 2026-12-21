# LensDB - Image Description Tool

A Go tool that processes images in a folder, generates descriptions using an Ollama vision model (or optionally the Anthropic API), creates semantic embeddings using Ollama, and stores them in a SQLite database with vector and full-text search capabilities.

## Installation

```bash
go mod download
make
```

Run the tests with `make test`.

> **Note:** Build via `make` (or `go build -tags fts5`) to enable full-text search. A plain `go build` omits fts5 support.

## Usage

### Processing Images

#### Using run.sh (with dotenvx)

```bash
# Run with run.sh (reads API key from .env file via dotenvx)
./run.sh /path/to/images

# Specify custom database path
./run.sh /path/to/images custom.db
```

#### Direct usage

```bash
# Run with default Ollama vision model (qwen3.5:9b) — no Anthropic key needed
./lensdb /path/to/images

# Use a different Ollama vision model
./lensdb /path/to/images -vision-model llava:13b

# Use Anthropic Claude instead of Ollama for descriptions
export ANTHROPIC_API_KEY=your-api-key-here
./lensdb /path/to/images -use-anthropic

# With remote Ollama and custom database
./lensdb /path/to/images -ollama-url http://192.168.1.100:11434 -db custom.db

# Specify custom embedding model
./lensdb /path/to/images -embedding-model nomic-embed-text
```

### Searching Images

Search your processed images using natural language queries:

```bash
# Basic search
./lensdb -search "sunset over mountains"

# Search with custom database and Ollama server
./lensdb -search "people smiling" -db custom.db -ollama-url http://192.168.1.100:11434

# Or set via environment variables
export OLLAMA_URL=http://192.168.1.100:11434
./lensdb -search "dogs playing"
```

Search uses hybrid ranking: similarity to the photos, similarity to their descriptions, and full-text search results are merged using Reciprocal Rank Fusion, so both semantic and keyword matches surface. Keyword search accepts ordinary text as well as [FTS5 syntax](https://www.sqlite.org/fts5.html#full_text_query_syntax) such as `"exact phrase"` or `dog OR cat`; if no description contains all the words, matches on some of them count.

### Finding Similar Images

Find images similar to a specific image already in your database:

```bash
./lensdb -similar /path/to/image.jpg

# With custom database
./lensdb -similar /path/to/image.jpg -db custom.db
```

The image must already be indexed. Run lensdb on its folder first if it isn't.

### Web Interface

```bash
# Start web interface on default port 8080
./lensdb -web

# Use custom port
./lensdb -web -port 3000

# With custom database and Ollama configuration
./lensdb -web -port 3000 -db custom.db -ollama-url http://192.168.1.100:11434

# Allow access from other machines on your network
./lensdb -web -host 0.0.0.0
```

Open `http://localhost:8080` (or your specified port) to search interactively. Each result has a "Find Similar" button; the matches are listed below the selected image.

The server listens on `localhost` only by default. Full-size images are served only for paths that are indexed in the database.

#### Downloading originals from Proton Drive

Results for files inside the local Proton Drive folder (`~/Library/CloudStorage/ProtonDrive-…-folder/…`) get a "Download" link. The server fetches the original with the [Proton Drive CLI](https://proton.me/download/drive/cli/index.html) (`proton-drive filesystem download`) and sends it to the browser as an attachment. Local path `…/ProtonDrive-…-folder/Photos/x.jpg` becomes `/my-files/Photos/x.jpg` in Proton Drive. As with `/image/`, only indexed paths can be downloaded.

The CLI must be executable and logged in (`proton-drive auth login`). It is looked up at `~/bin/proton-drive`; use `-proton-drive` or `PROTON_DRIVE_BIN` to point elsewhere.

### Reindexing

Rebuild the vector and full-text search indexes from the descriptions already stored in the database. Useful after switching embedding models or when the indexes become out of sync:

```bash
./lensdb -reindex

# With a custom database or Ollama server
./lensdb -reindex -db custom.db -ollama-url http://192.168.1.100:11434
```

To switch to another embedding model, pass it once. LensDB remembers the model in the database and uses it from then on:

```bash
./lensdb -reindex -embedding-model nomic-embed-text
```

Nothing is written until all embeddings are ready, so an interrupted run leaves the existing indexes usable. Searching with a different model than the database was indexed with is refused, because the vectors can't be compared.

### Refreshing Descriptions

LensDB records which vision model and prompt version wrote each description. After changing the vision model or updating LensDB, re-describe only the outdated images in a folder:

```bash
./lensdb /path/to/images -refresh
```

This reads the original files, so photos that are only in cloud storage get downloaded. You can interrupt this and run it again; finished images are skipped. To compare models first, use a separate database: `./lensdb /path/to/samples -db test.db -vision-model gemma3:12b`.

### Photo Index

Besides the descriptions, LensDB embeds the photos themselves with `embeddinggemma-2`. Search compares your query with both, and Find Similar compares the photos directly. The index is updated after every processing run. To add the photos of an existing database:

```bash
ollama pull embeddinggemma-2   # needs Ollama 0.40.4 or later
./lensdb -index-photos
```

This uses the thumbnails stored in the database, so it doesn't read (or download) the original files. It can be interrupted and resumed. Without the model, LensDB falls back to descriptions only.

### Cleanup

Remove database entries for image files that no longer exist on disk. Useful after moving, renaming, or deleting images:

```bash
./lensdb -cleanup

# With a custom database
./lensdb -cleanup -db custom.db
```

Displays a live `[n/total]` progress counter while checking, prints each removed path, and finishes with a summary.

Entries for files deleted from a folder that still exists are removed right away. If an entry's whole folder is missing (for example, because an external drive isn't mounted), cleanup lists those folders and asks before removing their entries.

## Flags

Flags can go before or after the image folder. Command-line flags override environment variables:

- `-db`: Path to SQLite database file (default: `~/.lensdb.db`)
- `-ollama-url`: Ollama server URL (env: `OLLAMA_URL`, default: `http://localhost:11434`)
- `-embedding-model`: Ollama embedding model (env: `OLLAMA_EMBEDDING_MODEL`, default: the model the database was indexed with, or `bge-m3`)
- `-vision-model`: Ollama vision model for image descriptions (env: `OLLAMA_VISION_MODEL`, default: `qwen3.5:9b`)
- `-use-anthropic`: Use Anthropic Claude for image descriptions instead of Ollama
- `-api-key`: Anthropic API key (env: `ANTHROPIC_API_KEY`, only needed with `-use-anthropic`)
- `-search`: Search query for semantic image search
- `-similar`: Find images similar to the specified image path
- `-web`: Start web interface for interactive searching
- `-port`: Port for web interface (default: `8080`)
- `-host`: Interface for the web server to listen on (default: `localhost`; use `0.0.0.0` for network access)
- `-proton-drive`: Proton Drive CLI used for the web interface's download links (env: `PROTON_DRIVE_BIN`, default: `~/bin/proton-drive`)
- `-reindex`: Rebuild vector and full-text search indexes from existing descriptions
- `-index-photos`: Add photos missing from the photo index, using the stored thumbnails
- `-cleanup`: Remove database entries for image files that no longer exist on disk
- `-path`: Restrict search/similar results to images within this directory
- `-replace`: Re-process and overwrite descriptions for images already in the database
- `-refresh`: Re-process only images described by a different vision model or an older prompt

## Supported Image Formats

- JPEG (.jpg, .jpeg)
- PNG (.png)
- GIF (.gif)
- WebP (.webp)

## Features

- **Ollama-First Descriptions**: Image descriptions are generated locally using any Ollama vision model (default: `qwen3.5:9b`) — no Anthropic API key required.
- **Anthropic Claude Option**: Use Claude Sonnet via `-use-anthropic` for cloud-based descriptions.
- **Hybrid Search**: Combines vector similarity (semantic) and FTS5 full-text search via Reciprocal Rank Fusion for better results than either alone.
- **Web Interface**: Interactive browser-based search with real-time results and "Find Similar" buttons.
- **Find Similar Images**: Discover visually similar images by comparing photo embeddings (or their descriptions, for photos not in the photo index) — available in both CLI and web modes.
- **Smart Duplicate Detection**: Images already in the database are automatically skipped.
- **Reindex**: Rebuild indexes at any time without re-describing images — useful after switching embedding models.
- **Cleanup**: Remove stale database entries for images that have been moved or deleted, with a live progress counter.
- **Automatic Image Resizing**: Images are resized to 1000px on the longest side before being sent to the vision model, using Catmull-Rom interpolation for quality.
- **Remote Ollama Support**: Connect to Ollama on any machine in your network.

## Prerequisites

- **Ollama**: Install and run [Ollama](https://ollama.com/)
- **Vision Model**: Pull the default vision model:
  ```bash
  ollama pull qwen3.5:9b
  ```
- **Embedding Model**: Pull the default embedding model:
  ```bash
  ollama pull bge-m3
  ```
- **Photo Model** *(optional)*: Used to search and compare the photos themselves. Needs Ollama 0.40.4 or later:
  ```bash
  ollama pull embeddinggemma-2
  ```
- **Anthropic API Key** *(optional)*: Only required with `-use-anthropic`. Get your key from [Anthropic Console](https://console.anthropic.com/).

### GPU memory

The defaults run on an 8 GB GPU. `qwen3.5:9b` partly spills into system memory there. Single texts are embedded on the CPU so that the embedding model doesn't push the vision model out of VRAM for every image; only `-reindex` and the photo index use the GPU for embeddings.

## Environment Variables

```bash
export OLLAMA_URL=http://192.168.1.100:11434   # default: http://localhost:11434
export OLLAMA_VISION_MODEL=llava:13b           # default: qwen3.5:9b
export OLLAMA_EMBEDDING_MODEL=nomic-embed-text # default: bge-m3

# Only needed when using -use-anthropic
export ANTHROPIC_API_KEY=your-api-key-here
```

These can be set in a `.env` file when using `run.sh` with dotenvx.

## Database Schema

```sql
-- Main table for image metadata
CREATE TABLE image_descriptions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT NOT NULL,
    foldername TEXT NOT NULL,
    path TEXT NOT NULL UNIQUE,
    description TEXT NOT NULL,
    embedding BLOB,
    thumbnail BLOB,
    described_by TEXT, -- vision model and prompt version
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);

-- Virtual table for vector similarity search (1024-dim, matches bge-m3)
CREATE VIRTUAL TABLE vec_descriptions USING vec0(
    embedding float[1024] distance_metric=cosine
);

-- Virtual table for full-text search (requires -tags fts5 build)
CREATE VIRTUAL TABLE fts_descriptions USING fts5(description);

-- Virtual table for photo embeddings (embeddinggemma-2)
CREATE VIRTUAL TABLE vec_photos USING vec0(
    embedding float[768] distance_metric=cosine
);

-- Remembers the embedding model the database was indexed with
CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
```

The vec table is created with the vector size of the embedding model in use. Databases from earlier versions are upgraded on first start: the vector index is rebuilt from the stored embeddings to rank by cosine similarity, without calling Ollama.

## Example

### Processing Images

```bash
./lensdb ~/Pictures/vacation
```

This will:
1. Scan all images recursively in `~/Pictures/vacation`
2. Skip images already in the database
3. Resize large images to 1000px maximum on the longest side
4. Describe each new image with `qwen3.5:9b` via Ollama
5. Generate 1024-dim embeddings using `bge-m3`
6. Store results in `~/.lensdb.db`

Run the same command again at any time — only new images are processed.

### Searching Images

```bash
./lensdb -search "beach sunset"
```

This generates a query embedding, runs vector + full-text search, merges the results, and returns the top 10 matches with paths and descriptions.

## Querying the Database Directly

```bash
sqlite3 ~/.lensdb.db "SELECT filename, description FROM image_descriptions;"
```

## Dependencies

- **github.com/mattn/go-sqlite3** (v1.14.52): SQLite database driver (CGO)
- **github.com/asg017/sqlite-vec-go-bindings** (v0.1.6): SQLite vector search extension
- **golang.org/x/image** (v0.47.0): Image processing and WebP support

### System Requirements

- Go 1.26.0 or higher
- CGO enabled (required for SQLite compilation)
- Ollama running locally or on a remote server
- Anthropic API key only required with `-use-anthropic`
