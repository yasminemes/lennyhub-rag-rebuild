import anthropic
from sentence_transformers import SentenceTransformer

from config import QDRANT_DB_PATH, COLLECTION_NAME, EMBEDDING_MODEL, ANTHROPIC_MODEL, TOP_K
from ingest import get_client

_embedder: SentenceTransformer | None = None


def _get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBEDDING_MODEL)
    return _embedder


def search(query: str, n_results: int = TOP_K) -> list:
    client = get_client()
    embedder = _get_embedder()
    vector = embedder.encode(query).tolist()
    return client.search(
        collection_name=COLLECTION_NAME,
        query_vector=vector,
        limit=n_results,
        with_payload=True,
    )


def format_context(hits: list) -> tuple[str, list[dict]]:
    context_parts = []
    sources = []
    seen_episodes = set()

    for i, hit in enumerate(hits):
        p = hit.payload
        context_parts.append(
            f"[EXCERPT {i + 1}]\n"
            f"Episode: {p['title']}\n"
            f"Guest: {p['guest']}\n"
            + (f"Date: {p['date']}\n" if p.get("date") else "")
            + f"Content: {p['text']}\n"
        )
        if p["episode_id"] not in seen_episodes:
            seen_episodes.add(p["episode_id"])
            sources.append({
                "title": p["title"],
                "guest": p["guest"],
                "date": p.get("date", ""),
                "episode_number": p.get("episode_number", ""),
                "relevance": round(hit.score, 3),
            })

    return "\n---\n".join(context_parts), sources


SYSTEM_PROMPT = """You are an expert research assistant for Lenny's Podcast. You have access to excerpts from podcast transcripts and your job is to give precise, insightful answers based on what guests and Lenny actually said.

When answering:
- Synthesize insights across multiple episodes when relevant
- Quote or closely paraphrase what guests said, with attribution (Guest Name, Episode Title)
- Highlight when multiple experts agree or disagree on a topic
- Be specific — avoid vague generalities
- If the excerpts don't fully answer the question, say so clearly"""


def generate_answer(query: str, n_results: int = TOP_K) -> dict:
    hits = search(query, n_results)
    if not hits:
        return {"answer": "No relevant transcript content found. Make sure transcripts are ingested first.", "sources": [], "usage": {}}

    context, sources = format_context(hits)
    client = anthropic.Anthropic()

    response = client.messages.create(
        model=ANTHROPIC_MODEL,
        max_tokens=2048,
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"Here are relevant excerpts from Lenny's Podcast transcripts:\n\n{context}",
                        "cache_control": {"type": "ephemeral"},
                    },
                    {
                        "type": "text",
                        "text": f"Question: {query}\n\nPlease provide a comprehensive answer based on what the guests said in these excerpts.",
                    },
                ],
            }
        ],
    )

    return {
        "answer": response.content[0].text,
        "sources": sources,
        "usage": {
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
            "cache_read": getattr(response.usage, "cache_read_input_tokens", 0),
            "cache_creation": getattr(response.usage, "cache_creation_input_tokens", 0),
        },
    }
