# LennyRAG Rebuild

A local RAG tool that turns 297 plain-text transcripts from [Lenny's Podcast](https://www.lennysnewsletter.com/podcast) into a queryable database. Ask it a question in the terminal, get a cited answer back — episode, guest, and a relevance score.

Runs entirely on your laptop. No servers, no accounts beyond an Anthropic API key.

---

## How to Run

**1. Install dependencies**
```bash
pip install -r requirements.txt
```

**2. Add your transcripts**

Drop your `.txt` transcript files into `data/transcripts/`. One file per episode. The tool reads metadata (episode number, guest, date) from the filename and the first 15 lines of each file if present.

**3. Index**
```bash
python main.py ingest
```
First run downloads the embedding model (~90MB). Subsequent runs skip already-indexed episodes.

**4. Ask questions**
```bash
# Single question
python main.py ask "How do the best PMs think about prioritization?"

# Interactive REPL
python main.py interactive

# Check what's indexed
python main.py stats
```

**Re-index everything from scratch**
```bash
python main.py ingest --reset
```

**Environment**

Set your Anthropic API key before querying:
```bash
export ANTHROPIC_API_KEY=your-key-here
```

---

## How It Differs from the Original

The original: [traversaal-ai/lennyhub-rag](https://github.com/traversaal-ai/lennyhub-rag)

| | Original LennyHub RAG | This Rebuild |
|---|---|---|
| **LLM** | OpenAI (GPT) | Claude (`claude-sonnet-4-6`) with prompt caching |
| **RAG approach** | LightRAG — knowledge graph with entity + relationship extraction | Dense vector RAG — semantic similarity over chunked text |
| **Search modes** | Hybrid, local, global, naive | Single cosine similarity search |
| **Qdrant** | Runs as a separate local server (shell scripts to start/stop) | Embedded local mode — no server, no startup scripts |
| **Interface** | Streamlit web app + CLI | CLI only (Rich-formatted terminal output) |
| **Setup complexity** | 50+ files, parallel processing pipeline, graph visualizer | 4 core files |
| **Graph features** | Interactive network graph of 544 people and connections | None |

**The core trade-off:** The original builds a knowledge graph — it extracts entities and relationships from transcripts, which gives it richer cross-episode reasoning and multiple search modes. This rebuild skips that step entirely and goes straight to dense vector search + Claude synthesis. It's simpler, faster to set up, and avoids the OpenAI dependency, but it doesn't have the graph layer or Streamlit UI.

Both tools use Qdrant and run locally on your machine.
