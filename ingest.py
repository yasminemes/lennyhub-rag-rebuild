import re
import uuid
from pathlib import Path
from typing import Optional

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue
from sentence_transformers import SentenceTransformer
from rich.console import Console
from rich.progress import track

from config import DATA_DIR, QDRANT_DB_PATH, COLLECTION_NAME, EMBEDDING_MODEL, EMBEDDING_DIM, CHUNK_SIZE, CHUNK_OVERLAP

console = Console()


def get_client() -> QdrantClient:
    return QdrantClient(path=QDRANT_DB_PATH)


def ensure_collection(client: QdrantClient):
    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME not in existing:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        )


def _parse_metadata_from_filename(stem: str) -> dict:
    """Try to extract episode number and title from filename stem."""
    # Patterns: "123_-_Title", "123 - Title", "ep123_Title", plain stem
    m = re.match(r"^(?:ep)?(\d+)[_\s\-]+(.+)$", stem, re.IGNORECASE)
    if m:
        return {"episode_number": m.group(1), "title": m.group(2).replace("_", " ").strip()}
    return {"episode_number": "", "title": stem.replace("_", " ").strip()}


def _parse_metadata_from_header(lines: list[str]) -> dict:
    """Scan first 15 lines for key: value metadata."""
    meta = {"guest": "", "date": ""}
    for line in lines[:15]:
        for key in ("guest", "date", "episode", "title"):
            m = re.match(rf"^{key}[:\s]+(.+)$", line.strip(), re.IGNORECASE)
            if m:
                meta[key] = m.group(1).strip()
    return meta


def load_transcript(filepath: Path) -> Optional[dict]:
    try:
        text = filepath.read_text(encoding="utf-8", errors="replace")
    except Exception as e:
        console.print(f"[red]Error reading {filepath.name}: {e}[/red]")
        return None

    if not text.strip():
        return None

    lines = text.splitlines()
    file_meta = _parse_metadata_from_filename(filepath.stem)
    header_meta = _parse_metadata_from_header(lines)

    return {
        "episode_id": filepath.stem,
        "title": header_meta.get("title") or file_meta["title"],
        "guest": header_meta.get("guest") or "Unknown",
        "date": header_meta.get("date") or "",
        "episode_number": file_meta["episode_number"],
        "transcript": text,
    }


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start += chunk_size - overlap
    return chunks


def _episode_already_indexed(client: QdrantClient, episode_id: str) -> bool:
    results = client.scroll(
        collection_name=COLLECTION_NAME,
        scroll_filter=Filter(
            must=[FieldCondition(key="episode_id", match=MatchValue(value=episode_id))]
        ),
        limit=1,
        with_payload=False,
        with_vectors=False,
    )
    return len(results[0]) > 0


def ingest_transcripts(transcripts_dir: Path = DATA_DIR, reset: bool = False):
    client = get_client()

    if reset:
        existing = [c.name for c in client.get_collections().collections]
        if COLLECTION_NAME in existing:
            client.delete_collection(COLLECTION_NAME)
            console.print("[yellow]Cleared existing collection.[/yellow]")

    ensure_collection(client)

    files = sorted(transcripts_dir.glob("*.txt"))
    if not files:
        console.print(f"[red]No .txt files found in {transcripts_dir}[/red]")
        console.print("Drop your transcript .txt files into data/transcripts/ and re-run.")
        return

    console.print(f"[green]Found {len(files)} transcript files.[/green]")
    embedder = SentenceTransformer(EMBEDDING_MODEL)

    total_chunks = 0
    skipped = 0

    for filepath in track(files, description="Indexing..."):
        if _episode_already_indexed(client, filepath.stem):
            skipped += 1
            continue

        data = load_transcript(filepath)
        if not data:
            continue

        chunks = chunk_text(data["transcript"])
        vectors = embedder.encode(chunks, show_progress_bar=False, batch_size=64).tolist()

        points = [
            PointStruct(
                id=str(uuid.uuid4()),
                vector=vec,
                payload={
                    "episode_id": data["episode_id"],
                    "title": data["title"],
                    "guest": data["guest"],
                    "date": data["date"],
                    "episode_number": data["episode_number"],
                    "chunk_index": i,
                    "total_chunks": len(chunks),
                    "text": chunk,
                },
            )
            for i, (chunk, vec) in enumerate(zip(chunks, vectors))
        ]

        # Upsert in batches of 100
        for b in range(0, len(points), 100):
            client.upsert(collection_name=COLLECTION_NAME, points=points[b : b + 100])

        total_chunks += len(chunks)

    console.print(f"[bold green]Done![/bold green] Indexed {total_chunks} new chunks. Skipped {skipped} already-indexed episodes.")
    info = client.get_collection(COLLECTION_NAME)
    console.print(f"[blue]Total vectors in DB: {info.points_count:,}[/blue]")
