# config.py
#
# Central place for every setting pulled from .env. Every other module
# imports from here instead of calling load_dotenv() and os.getenv()
# on its own, which is how you end up with two modules quietly reading
# two different embedding models.

import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-001")
# gemini-2.0-flash was deprecated and shut down June 1, 2026. Use one of
# the current free-tier eligible models instead. gemini-2.5-flash-lite
# gives the highest free-tier RPM/RPD of the group, which matters here
# since query rewriting fires one call per retrieve(); switch to
# gemini-2.5-flash if you want stronger rewrites and can afford fewer
# requests per minute.
CHAT_MODEL = os.getenv("CHAT_MODEL", "gemini-2.5-flash-lite")

RETRIEVAL_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", "8"))
FINAL_TOP_K = int(os.getenv("FINAL_TOP_K", "3"))

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "400"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "60"))

CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_data")

# "cross_encoder" runs a small local model, no API calls, fast even with
# a big shortlist. "llm" uses Gemini to score each candidate, one call
# per candidate, slower and costs tokens but needs no extra dependency.
RERANKER_TYPE = os.getenv("RERANKER_TYPE", "cross_encoder")
CROSS_ENCODER_MODEL = os.getenv("CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

if not GEMINI_API_KEY or GEMINI_API_KEY == "your_api_key_here":
    print("WARNING: GEMINI_API_KEY is not set. Copy .env.example to .env and add your key.")
