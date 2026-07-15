# embeddings.py
#
# One embedding function that every store in this repo calls. The
# dimension is auto-discovered with a probe embedding the first time
# it's needed, instead of being hardcoded, so swapping EMBEDDING_MODEL
# in .env just works without touching this file.

from google import genai
from config import GEMINI_API_KEY, EMBEDDING_MODEL

client = genai.Client(api_key=GEMINI_API_KEY)

_embedding_dim = None


def get_embedding_dim() -> int:
    """
    Return the embedding dimension for EMBEDDING_MODEL, discovering it
    with a single cheap probe call the first time it's needed and
    caching the result for the rest of the process.
    """
    global _embedding_dim
    if _embedding_dim is None:
        probe = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents="dimension probe"
        )
        _embedding_dim = len(probe.embeddings[0].values)
    return _embedding_dim


def embed_text(text: str) -> list[float]:
    """Convert a single piece of text into an embedding vector."""
    result = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text
    )
    return result.embeddings[0].values


def embed_batch(texts: list[str]) -> list[list[float]]:
    """
    Embed multiple texts in one call. Cheaper and faster than calling
    embed_text() in a loop when indexing a lot of chunks.
    """
    result = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts
    )
    return [e.values for e in result.embeddings]
