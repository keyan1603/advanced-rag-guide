# main.py
#
# Demo script. Indexes the knowledge base once, then runs a few
# queries through the full advanced pipeline so you can see chunking,
# hybrid search, query rewriting, reranking, and parent-child expansion
# working together. Run this after filling in your .env file.

from advanced_rag_retriever import AdvancedRAGRetriever
from knowledge_base import KNOWLEDGE_BASE


def print_results(query: str, results: list):
    print(f"\nQuery: {query}")
    print("-" * 60)
    for i, item in enumerate(results, 1):
        print(f"{i}. {item['document']['title']} (score: {round(item['relevance_score'], 3)})")
        print(f"   {item['document']['content'][:150].strip()}...")


def main():
    retriever = AdvancedRAGRetriever(KNOWLEDGE_BASE)

    print("Indexing knowledge base...")
    retriever.index()

    # Each query below fires 1 chat call for query rewriting (2 more
    # rewrites retrieved against) plus embedding calls for indexing.
    # Trim this list, or pass use_query_rewriting=False above, if you're
    # close to a free tier rate limit. See README.md > Staying Within
    # the Free Tier.
    test_queries = [
        "What does DEPLOY_ERR_309 mean?",
        "How do I undo a bad release?",
        "What should I watch after pushing to production?"
    ]

    for query in test_queries:
        results = retriever.retrieve(query, top_k=2)
        print_results(query, results)


if __name__ == "__main__":
    main()
