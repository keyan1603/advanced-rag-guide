# parent_child.py
#
# Small chunks are good for matching (a tight, specific chunk scores
# higher against a specific query) but bad for context (the agent
# often needs the surrounding paragraph, not just the two sentences
# that happened to match). Parent-child retrieval keeps the best of
# both: search over small child chunks, but hand the agent the full
# parent document the winning chunk came from.

class ParentChildStore:
    def __init__(self, knowledge_base: list):
        """Build a lookup from parent_id back to the full original document."""
        self.parents = {doc["id"]: doc for doc in knowledge_base}

    def expand(self, retrieved_chunks: list) -> list:
        """
        Replace each retrieved chunk with its full parent document,
        de-duplicating when two chunks from the same parent both made
        the shortlist. Keeps the highest relevance_score seen for that
        parent.
        """
        best_by_parent = {}
        for item in retrieved_chunks:
            parent_id = item["document"]["parent_id"]
            score = item.get("rerank_score", item["relevance_score"])
            if parent_id not in best_by_parent or score > best_by_parent[parent_id]["relevance_score"]:
                parent_doc = self.parents[parent_id]
                best_by_parent[parent_id] = {
                    "document": parent_doc,
                    "relevance_score": score
                }

        expanded = list(best_by_parent.values())
        expanded.sort(key=lambda x: x["relevance_score"], reverse=True)
        return expanded
