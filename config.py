from pathlib import Path

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data" / "transcripts"
QDRANT_DB_PATH = str(BASE_DIR / "qdrant_db")

ANTHROPIC_MODEL = "claude-sonnet-4-6"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

COLLECTION_NAME = "lenny_transcripts"

CHUNK_SIZE = 800    # words
CHUNK_OVERLAP = 100  # words
TOP_K = 8
