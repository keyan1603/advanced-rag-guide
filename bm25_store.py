# bm25_store.py
#
# Classic keyword search using BM25. This is what catches exact terms
# like "DEPLOY_ERR_309" that vector search can miss or under-rank,
# since an error code doesn't carry much semantic meaning for an
# embedding model to latch onto.

from rank_bm25 import BM25Okapi


def _tokenize(text: str) -> list:
    """Lowercase, split on whitespace. BM25 does not need anything fancier."""
    return text.lower().replace("_", " ").split()


class BM25Store:
    def __init__(self):
        self.chunks = []
        self.bm25 = None

    def index_chunks(self, chunks: list):
        """Save chunks for keyword search. Chunks come from chunking.py."""
        self.chunks = chunks
        tokenized = [_tokenize(c["text"]) for c in chunks]
        self.bm25 = BM25Okapi(tokenized)
        print(f"Indexed {len(chunks)} chunks into BM25")

    def retrieve(self, query: str, top_k: int = 8) -> list:
        """
        Retrieve top-k chunks by BM25 score. Returns the same
        {document, relevance_score} shape used by the vector stores in
        the previous post, so it can be merged with vector results.
        """
        if self.bm25 is None:
            raise RuntimeError("Call index_chunks() before retrieve()")

        scores = self.bm25.get_scores(_tokenize(query))
        ranked = sorted(zip(self.chunks, scores), key=lambda pair: pair[1], reverse=True)

        retrieved = []
        for chunk, score in ranked[:top_k]:
            if score <= 0:
                continue
            retrieved.append({
                "document": chunk,
                "relevance_score": float(score)
            })
        return retrieved
