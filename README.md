# Advanced RAG Guide

Companion code for the blog post "Advanced RAG: Chunking, Hybrid Search, and Reranking for Retrieval That Actually Works" on [karthiksolution.wordpress.com](https://karthiksolution.wordpress.com).

This repo builds on the vector database guide from the previous post and adds:

- Three chunking strategies (fixed-size, recursive, semantic)
- Hybrid search combining BM25 keyword search with vector search
- Query rewriting to catch phrasing mismatches
- LLM-based reranking of the retrieved shortlist
- Parent-child retrieval so small chunks match precisely but full context gets returned

## Prerequisites (Windows)

1. **Python 3.10 or later.** Download from [python.org/downloads](https://www.python.org/downloads/). During install, check the box that says "Add python.exe to PATH".
2. **A Gemini API key.** Get one free at [aistudio.google.com/apikey](https://aistudio.google.com/apikey).
3. **Git** (optional, only needed if cloning instead of downloading the zip). Get it from [git-scm.com](https://git-scm.com/download/win).

No database server or Docker install is required. Chroma runs locally and persists to a folder on disk, and BM25 runs entirely in memory. The reranker downloads a small model (about 90 MB) from Hugging Face the first time it runs, and caches it on disk after that, so the very first query will be slower than every one after it.

## Setup

Open Command Prompt or PowerShell and run the following from the folder where you extracted this repo.

### 1. Create a virtual environment

```
python -m venv venv
venv\Scripts\activate
```

Your prompt should now start with `(venv)`. Every command below assumes this is active.

### 2. Install dependencies

```
pip install -r requirements.txt
```

This installs `google-genai`, `chromadb`, `rank-bm25`, `sentence-transformers`, `python-dotenv`, and `numpy`. The first install can take a few minutes since `sentence-transformers` pulls in `torch`, which is a large download.

### 3. Configure your API key

Copy `.env.example` to `.env`:

```
copy .env.example .env
```

Open `.env` in Notepad and replace `your_api_key_here` with your actual Gemini API key.

Note for Windows users: File Explorer sometimes hides files that start with a dot, which can make `.env.example` invisible in the file picker. If you don't see it, type the filename directly into the Explorer address bar, or use the `copy` command above instead of drag and drop.

### 4. Run the demo

```
python main.py
```

The first run will index the knowledge base into Chroma and BM25 (takes a few seconds), then run three test queries through the full pipeline and print the results with scores.

## Project Structure

```
advanced-rag-guide/
  .env.example              Template for secrets and settings
  requirements.txt          Python dependencies
  config.py                 Loads .env, central settings
  embeddings.py             Embedding calls with auto-discovered dimension
  knowledge_base.py         Sample documents (deployment domain)
  chunking.py                 Fixed-size, recursive, and semantic chunking
  vector_store.py             Chroma wrapper indexing chunks
  bm25_store.py               Keyword search over chunks
  hybrid_retriever.py         Reciprocal Rank Fusion of vector + keyword results
  query_rewriter.py           LLM-based query expansion
  reranker.py                 LLM-based relevance reranking
  parent_child.py             Expands winning chunks back to full parent docs
  advanced_rag_retriever.py   Top-level retriever tying everything together
  main.py                     Demo script
```

## Trying Individual Pieces

Each module works on its own, so you can experiment with one technique at a time instead of running the full pipeline.

```python
from chunking import chunk_knowledge_base
from knowledge_base import KNOWLEDGE_BASE

chunks = chunk_knowledge_base(KNOWLEDGE_BASE, strategy="semantic")
print(len(chunks), "chunks created")
```

To turn off query rewriting or reranking and see how results change:

```python
from advanced_rag_retriever import AdvancedRAGRetriever
from knowledge_base import KNOWLEDGE_BASE

retriever = AdvancedRAGRetriever(
    KNOWLEDGE_BASE,
    use_query_rewriting=False,
    use_reranking=False
)
retriever.index()
results = retriever.retrieve("How do I undo a bad release?")
```

## Staying Within the Free Tier

Two things in this repo are already designed to keep API usage low:

- **Reranking is local by default.** `RERANKER_TYPE=cross_encoder` runs entirely on your machine, zero API calls. Only `RERANKER_TYPE=llm` costs a request per candidate.
- **Embeddings and chat calls are the only things that touch the API.** Query rewriting fires one chat call per `retrieve()`. Indexing fires embedding calls, one batch call for all chunks, not one per chunk.

If you're still hitting 429 errors:

1. **Check which model you're actually calling.** `gemini-2.0-flash` was deprecated and shut down on June 1, 2026. If your `.env` still has it, or you copied a `CHAT_MODEL` value from an older tutorial, that's the fix, switch to `gemini-2.5-flash-lite` (the default in `.env.example`) or `gemini-2.5-flash`.
2. **Check the live limits for your project**, not a number from a blog post, at [aistudio.google.com](https://aistudio.google.com/) under your API key's rate limit view. Free tier limits change fairly often and vary by region and account.
3. **Turn off query rewriting while you're iterating**: `AdvancedRAGRetriever(KNOWLEDGE_BASE, use_query_rewriting=False)`. This removes one chat call per query, which matters most while you're re-running `main.py` repeatedly during development.
4. **Reduce the query count in `main.py`** while testing changes. Three test queries becomes three chat calls just for rewriting, run one at a time if you're close to a per-minute limit.
5. **If you hit a daily (RPD) limit, wait for reset at midnight Pacific Time** rather than retrying, retries won't help until the quota resets. A per-minute (RPM) limit clears within a minute.

## Common Issues

**`ModuleNotFoundError` when running main.py**
Your virtual environment probably is not active. Run `venv\Scripts\activate` again, you should see `(venv)` in your prompt before running any script.

**WARNING about GEMINI_API_KEY on every run**
Your `.env` file either does not exist yet or still has the placeholder value. Re-check step 3 above.

**Chroma indexing is slow the first time**
This is normal, Chroma builds its local index files on first write. Subsequent runs against the same `CHROMA_PERSIST_DIR` are much faster since it reuses what is already indexed.

**First query is slow, later ones are fast**
This is expected. The cross-encoder model downloads once from Hugging Face on first use and loads into memory, both one-time costs. If every query stays slow, check `RERANKER_TYPE` in `.env`, if it's set to `llm` you're paying one Gemini call per candidate on every query instead.

**`sentence-transformers` install fails or is very slow**
It pulls in `torch`, which is a large package. If you're on a constrained connection or just want to avoid installing it, set `RERANKER_TYPE=llm` in `.env` instead. It needs no extra dependency beyond `google-genai`, at the cost of one API call per candidate per query.

## Related Posts

- [Supercharging Agentic AI with RAG](https://karthiksolution.wordpress.com/2026/07/06/supercharging-agentic-ai-with-rag/)
- [Vector Databases for RAG](https://karthiksolution.wordpress.com/2026/07/10/vector-databases-for-rag-store-search-retrieve/)
