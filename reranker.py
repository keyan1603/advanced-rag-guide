# reranker.py
#
# Two reranking strategies behind one rerank() function.
#
# cross_encoder_rerank() is the default. It runs a small local model
# (cross-encoder/ms-marco-MiniLM-L-6-v2, about 90 MB) that scores every
# query-passage pair in a single batched call. No API calls, no
# per-candidate latency, runs fine on CPU. This is what production
# systems actually use for this step.
#
# llm_rerank() asks Gemini to score each candidate directly, one call
# per candidate. It needs no extra dependency beyond google-genai, but
# it does not scale, a shortlist of 8 candidates means 8 sequential API
# calls before the agent even starts answering. Keep it around for
# environments where installing sentence-transformers and torch is not
# an option, but do not default to it.

from config import RERANKER_TYPE, CROSS_ENCODER_MODEL, GEMINI_API_KEY, CHAT_MODEL
import math

_cross_encoder = None


def _sigmoid(x: float) -> float:
    """
    Map a raw cross-encoder logit to a 0-1 range for display. This is
    purely cosmetic, sigmoid is monotonic, so it never changes the
    ranking, a passage that scored higher as a raw logit still scores
    higher after this. It just turns numbers like -2.93 into 0.05,
    which reads a lot more like "low relevance" than a bare negative
    number does.
    """
    return 1.0 / (1.0 + math.exp(-x))


def _get_cross_encoder():
    """
    Lazily load the cross-encoder model on first use and cache it for
    the rest of the process. The first call downloads the model from
    Hugging Face (needs internet access, one time only, cached to disk
    after that), which is why this is not loaded at import time.
    """
    global _cross_encoder
    if _cross_encoder is None:
        from sentence_transformers import CrossEncoder
        _cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL)
    return _cross_encoder


def cross_encoder_rerank(query: str, candidates: list, keep_top: int = 3) -> list:
    """
    Score every candidate against the query in one batched model call,
    then return the top `keep_top` sorted by that score.

    The model outputs raw logits, unbounded, can be negative, which is
    correct but not very readable in a log line. Sorting happens on the
    raw logit; the sigmoid-normalized version is what gets stored and
    printed as rerank_score.
    """
    if not candidates:
        return []

    model = _get_cross_encoder()
    pairs = [(query, candidate["document"]["text"]) for candidate in candidates]
    raw_scores = model.predict(pairs)

    scored = [
        {**candidate, "rerank_score": _sigmoid(float(raw))}
        for candidate, raw in zip(candidates, raw_scores)
    ]
    scored.sort(key=lambda c: c["rerank_score"], reverse=True)
    return scored[:keep_top]


RERANK_PROMPT = """Score how relevant this passage is to the query, from 0 to 10.
0 means completely unrelated. 10 means it directly and fully answers the query.
Respond with ONLY the number, nothing else.

Query: {query}

Passage: {passage}

Score:"""

_llm_client = None


def _get_llm_client():
    global _llm_client
    if _llm_client is None:
        from google import genai
        _llm_client = genai.Client(api_key=GEMINI_API_KEY)
    return _llm_client


def llm_rerank(query: str, candidates: list, keep_top: int = 3) -> list:
    """
    Score each candidate's relevance with one Gemini call per candidate.
    Kept for reference and for setups that cannot install torch, but
    cross_encoder_rerank() is the default for a reason: this does not
    scale past a small shortlist without adding real latency.
    """
    client = _get_llm_client()
    scored = []
    for candidate in candidates:
        passage = candidate["document"]["text"]
        response = client.models.generate_content(
            model=CHAT_MODEL,
            contents=RERANK_PROMPT.format(query=query, passage=passage)
        )
        try:
            score = float(response.text.strip())
        except ValueError:
            score = candidate["relevance_score"]

        scored.append({**candidate, "rerank_score": score})

    scored.sort(key=lambda c: c["rerank_score"], reverse=True)
    return scored[:keep_top]


def rerank(query: str, candidates: list, keep_top: int = 3) -> list:
    """Dispatch to the reranker selected by RERANKER_TYPE in .env."""
    if RERANKER_TYPE == "llm":
        return llm_rerank(query, candidates, keep_top)
    return cross_encoder_rerank(query, candidates, keep_top)
