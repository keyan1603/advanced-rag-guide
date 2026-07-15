# advanced_rag_retriever.py
#
# Ties chunking, hybrid search, query rewriting, reranking, and
# parent-child expansion into a single retriever with the same
# retrieve(query, top_k) interface used throughout this series. This
# is a drop-in replacement for the Chroma, FAISS, Pinecone, or Qdrant
# stores from the previous post, so it plugs into RAGAgentWithLoop
# without any changes there.

from config import RETRIEVAL_TOP_K, FINAL_TOP_K
from chunking import chunk_knowledge_base
from vector_store import ChunkVectorStore
from bm25_store import BM25Store
from hybrid_retriever import HybridRetriever, reciprocal_rank_fusion
from query_rewriter import expand_query
from reranker import rerank
from parent_child import ParentChildStore


class AdvancedRAGRetriever:
    def __init__(self, knowledge_base: list, chunk_strategy: str = "recursive",
                 use_query_rewriting: bool = True, use_reranking: bool = True):
        self.knowledge_base = knowledge_base
        self.chunk_strategy = chunk_strategy
        self.use_query_rewriting = use_query_rewriting
        self.use_reranking = use_reranking

        self.vector_store = ChunkVectorStore()
        self.bm25_store = BM25Store()
        self.hybrid = HybridRetriever(self.vector_store, self.bm25_store)
        self.parent_child = ParentChildStore(knowledge_base)

    def index(self):
        """Chunk the knowledge base and index it into both stores."""
        chunks = chunk_knowledge_base(self.knowledge_base, strategy=self.chunk_strategy)
        self.vector_store.index_chunks(chunks)
        self.bm25_store.index_chunks(chunks)

    def retrieve(self, query: str, top_k: int = FINAL_TOP_K) -> list:
        """
        Full pipeline: rewrite the query into several phrasings, run
        hybrid search for each, fuse everything with RRF, rerank the
        shortlist, then expand the winning chunks back to their full
        parent documents before returning.
        """
        queries = expand_query(query) if self.use_query_rewriting else [query]

        per_query_results = [
            self.hybrid.retrieve(q, top_k=RETRIEVAL_TOP_K) for q in queries
        ]
        candidates = reciprocal_rank_fusion(per_query_results)[:RETRIEVAL_TOP_K]

        if self.use_reranking:
            candidates = rerank(query, candidates, keep_top=top_k)
        else:
            candidates = candidates[:top_k]

        return self.parent_child.expand(candidates)
