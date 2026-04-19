# LennyRAG Rebuild

## What This Is

A local RAG (Retrieval-Augmented Generation) tool that turns 297 plain-text transcripts from Lenny's Podcast into a queryable database. You ask it a question, it finds the relevant parts of the transcripts using semantic search, and gives you a concise answer with references — episode name, guest, and other key details.

The querying is smarter than a keyword search. It identifies related concepts across episodes and links ideas that appear in different conversations. That's the AI layer doing its job: understanding meaning, not just matching strings.

## Architecture

Three layers, matching the original brief:

**Filing Cabinet** (`data/transcripts/`, `qdrant_db/`)
Raw `.txt` transcript files live in `data/transcripts/`. On ingest, they are chunked into overlapping ~800-word segments, embedded into vectors, and stored in a local Qdrant vector database (`qdrant_db/`). This is the persistent index — the "map of concepts."

**Processing Layer** (`ingest.py`, `query.py`)
- `ingest.py` — loads transcripts, extracts metadata from filenames and headers, chunks text, generates embeddings via `sentence-transformers` (`all-MiniLM-L6-v2`), and upserts into Qdrant. Skips already-indexed episodes so re-runs are incremental.
- `query.py` — embeds the user's question, runs a cosine similarity search against Qdrant, formats the top-k chunks as numbered excerpts, then calls the Claude API to synthesize a cited answer. Uses prompt caching on the retrieved context block.

**Output Layer** (`main.py`)
CLI built with Click and Rich. Answers appear in a formatted panel with Markdown rendering. Sources appear in a table showing episode title, guest, date, and relevance score.

## Key Files

| File | Purpose |
|---|---|
| `config.py` | All settings: paths, model names, chunk size, top-k |
| `ingest.py` | Load → chunk → embed → store in Qdrant |
| `query.py` | Search → synthesize with Claude API |
| `main.py` | CLI entry point (ingest / ask / interactive / stats) |
| `data/transcripts/` | Drop your `.txt` transcript files here |
| `qdrant_db/` | Auto-created local vector index (do not edit manually) |

## Stack

- **Vector DB**: Qdrant (local persistent mode, no server required)
- **Embeddings**: `sentence-transformers` — `all-MiniLM-L6-v2` (384-dim, runs locally)
- **LLM**: Claude API — `claude-sonnet-4-6` with ephemeral prompt caching on retrieved context
- **CLI**: Click + Rich

## Usage

```bash
pip install -r requirements.txt

# Index transcripts (first run downloads embedding model ~90MB)
python main.py ingest

# Ask a question
python main.py ask "How do the best PMs think about prioritization?"

# Interactive REPL
python main.py interactive

# Check DB stats
python main.py stats
```

## Transcript Format

Plain `.txt` files, one per episode. Metadata is extracted best-effort:
1. Filename pattern: `123_-_Episode_Title.txt` → episode number + title
2. Header lines in first 15 lines: `Guest: Name`, `Date: 2024-01-01`
3. Falls back to filename stem as title, "Unknown" for guest

## Environment

Requires `ANTHROPIC_API_KEY` set in your environment.

## Adding New Transcripts

Drop new `.txt` files into `data/transcripts/` and run `python main.py ingest` again. Already-indexed episodes are skipped automatically. Use `--reset` to wipe and re-index everything.
