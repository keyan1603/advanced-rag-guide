# chunking.py
#
# Three chunking strategies, from simplest to smartest. Every function
# takes a document dict ({"id", "title", "content"}) and returns a list
# of chunk dicts, each carrying a parent_id back to the original
# document. That parent_id is what makes parent-child retrieval
# possible later in advanced_rag_retriever.py.

from config import CHUNK_SIZE, CHUNK_OVERLAP


def _make_chunk(doc: dict, chunk_index: int, text: str) -> dict:
    """Build a chunk dict with a stable id and a pointer back to its parent."""
    return {
        "chunk_id": f"{doc['id']}_chunk_{chunk_index}",
        "parent_id": doc["id"],
        "title": doc["title"],
        "text": text.strip()
    }


def fixed_size_chunk(doc: dict, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list:
    """
    Split on raw character count, with a fixed overlap between chunks.
    Simplest strategy, and the one most tutorials show first. It has no
    idea where a sentence or paragraph ends, so it will happily cut a
    sentence in half if that's where the character count lands.
    """
    text = doc["content"]
    chunks = []
    start = 0
    index = 0
    while start < len(text):
        end = start + chunk_size
        chunk_text = text[start:end]
        if chunk_text.strip():
            chunks.append(_make_chunk(doc, index, chunk_text))
            index += 1
        start += chunk_size - overlap
    return chunks


def recursive_chunk(doc: dict, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list:
    """
    Split on natural boundaries first (paragraphs, then sentences, then
    words), only falling back to a hard character cut as a last resort.
    This is the strategy most production RAG systems default to, since
    it respects sentence boundaries almost all of the time while still
    guaranteeing a maximum chunk size.
    """
    separators = ["\n\n", ". ", " "]

    def split_text(text: str, seps: list) -> list:
        if len(text) <= chunk_size:
            return [text] if text.strip() else []
        if not seps:
            # Last resort: hard cut at chunk_size, no natural boundary left.
            return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]

        sep = seps[0]
        pieces = text.split(sep)
        result = []
        current = ""
        for piece in pieces:
            candidate = current + sep + piece if current else piece
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current:
                    result.append(current)
                # This single piece might still be too big, recurse with
                # the next, finer-grained separator.
                if len(piece) > chunk_size:
                    result.extend(split_text(piece, seps[1:]))
                    current = ""
                else:
                    current = piece
        if current:
            result.append(current)
        return result

    raw_chunks = split_text(doc["content"], separators)

    # Apply overlap by prepending the tail of the previous chunk.
    overlapped = []
    for i, chunk_text in enumerate(raw_chunks):
        if i > 0 and overlap > 0:
            prev_tail = raw_chunks[i - 1][-overlap:]
            chunk_text = prev_tail + chunk_text
        overlapped.append(chunk_text)

    return [_make_chunk(doc, i, text) for i, text in enumerate(overlapped)]


def semantic_chunk(doc: dict, similarity_threshold: float = 0.75) -> list:
    """
    Split at sentence boundaries where meaning actually shifts, using
    embedding similarity between consecutive sentences instead of a
    character count. Two consecutive sentences with high similarity
    stay in the same chunk; a big drop in similarity signals a topic
    change and starts a new chunk.

    This is the most expensive strategy since it requires embedding
    every sentence, but it produces chunks that are far less likely to
    split a single idea across two pieces of context.
    """
    from embeddings import embed_batch
    import numpy as np

    sentences = [s.strip() for s in doc["content"].replace("\n", " ").split(". ") if s.strip()]
    if len(sentences) <= 1:
        return [_make_chunk(doc, 0, doc["content"])]

    sentence_embeddings = np.array(embed_batch(sentences))

    def cosine_sim(a, b):
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    chunks = []
    current_sentences = [sentences[0]]
    for i in range(1, len(sentences)):
        sim = cosine_sim(sentence_embeddings[i - 1], sentence_embeddings[i])
        if sim < similarity_threshold:
            chunks.append(". ".join(current_sentences) + ".")
            current_sentences = [sentences[i]]
        else:
            current_sentences.append(sentences[i])
    if current_sentences:
        chunks.append(". ".join(current_sentences) + ".")

    return [_make_chunk(doc, i, text) for i, text in enumerate(chunks)]


def chunk_knowledge_base(knowledge_base: list, strategy: str = "recursive") -> list:
    """
    Run every document in the knowledge base through the chosen
    strategy and return a flat list of chunks ready to embed and index.
    """
    strategy_fn = {
        "fixed": fixed_size_chunk,
        "recursive": recursive_chunk,
        "semantic": semantic_chunk
    }[strategy]

    all_chunks = []
    for doc in knowledge_base:
        all_chunks.extend(strategy_fn(doc))
    return all_chunks
