# hybrid_retriever.py
#
# Combines keyword search (BM25Store) and semantic search
# (ChunkVectorStore) using Reciprocal Rank Fusion (RRF). RRF merges two
# ranked lists using each item's RANK in each list, not its raw score,
# which sidesteps the problem of BM25 scores and cosine similarities
# living on completely different numeric scales.

RRF_K = 60  # standard constant from the original RRF paper, rarely needs tuning


def reciprocal_rank_fusion(result_lists: list, k: int = RRF_K) -> list:
    """
    result_lists: a list of ranked result lists, each shaped like
    [{"document": {...}, "relevance_score": float}, ...], already
    sorted best-first.

    Returns a single merged, re-ranked list using RRF scoring:
    score(doc) = sum over lists of 1 / (k + rank_in_that_list)
    """
    fused_scores = {}
    doc_lookup = {}

    for result_list in result_lists:
        for rank, item in enumerate(result_list):
            chunk_id = item["document"]["chunk_id"]
            doc_lookup[chunk_id] = item["document"]
            fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + 1.0 / (k + rank + 1)

    merged = [
        {"document": doc_lookup[chunk_id], "relevance_score": score}
        for chunk_id, score in fused_scores.items()
    ]
    merged.sort(key=lambda x: x["relevance_score"], reverse=True)
    return merged


class HybridRetriever:
    def __init__(self, vector_store, bm25_store):
        self.vector_store = vector_store
        self.bm25_store = bm25_store

    def retrieve(self, query: str, top_k: int = 8) -> list:
        """Run both retrievers and fuse the results with RRF."""
        vector_results = self.vector_store.retrieve(query, top_k=top_k)
        keyword_results = self.bm25_store.retrieve(query, top_k=top_k)

        fused = reciprocal_rank_fusion([vector_results, keyword_results])
        return fused[:top_k]
