# vector_store.py
#
# Same Chroma pattern from the vector database post, adapted to index
# chunks instead of whole documents. Each chunk keeps its parent_id in
# the metadata so the parent-child step later can look the original
# document back up.

import chromadb
from config import CHROMA_PERSIST_DIR
from embeddings import embed_batch, embed_text


class ChunkVectorStore:
    def __init__(self, collection_name: str = "advanced_rag_chunks", persist_dir: str = CHROMA_PERSIST_DIR):
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(name=collection_name)

    def index_chunks(self, chunks: list):
        """Embed and save chunks. Each chunk keeps a pointer to its parent doc."""
        ids = [c["chunk_id"] for c in chunks]
        contents = [c["text"] for c in chunks]
        metadatas = [{"title": c["title"], "parent_id": c["parent_id"]} for c in chunks]

        embeddings = embed_batch(contents)
        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=contents,
            metadatas=metadatas
        )
        print(f"Indexed {len(ids)} chunks into Chroma")

    def retrieve(self, query: str, top_k: int = 8) -> list:
        """Retrieve top-k most similar chunks by embedding similarity."""
        query_embedding = embed_text(query)
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )

        retrieved = []
        for i in range(len(results["ids"][0])):
            retrieved.append({
                "document": {
                    "chunk_id": results["ids"][0][i],
                    "parent_id": results["metadatas"][0][i]["parent_id"],
                    "title": results["metadatas"][0][i]["title"],
                    "text": results["documents"][0][i]
                },
                "relevance_score": 1 - results["distances"][0][i]
            })
        return retrieved
