# query_rewriter.py
#
# Expands a single user query into several phrasings before retrieval.
# Users rarely word their question the way your documents are worded,
# "how do I undo a bad release" and "rollback procedure" mean the same
# thing but share almost no vocabulary. Retrieving for several rewrites
# and merging the results catches more of these mismatches than
# retrieving for the raw query alone.

from google import genai
from config import GEMINI_API_KEY, CHAT_MODEL

client = genai.Client(api_key=GEMINI_API_KEY)

REWRITE_PROMPT = """You are helping a search system find relevant documents.
Given a user question, produce 2 alternative phrasings that preserve the
original meaning but use different words. This is for a deployment and
on-call operations knowledge base.

Rules:
- Return exactly 2 lines, one rewrite per line
- No numbering, no bullet points, no explanation
- Keep each rewrite as a single question or short phrase

User question: {query}"""


def expand_query(query: str) -> list:
    """
    Return a list containing the original query plus 2 LLM-generated
    rewrites, so the caller can retrieve against all 3 and merge.
    """
    response = client.models.generate_content(
        model=CHAT_MODEL,
        contents=REWRITE_PROMPT.format(query=query)
    )

    rewrites = [line.strip() for line in response.text.strip().split("\n") if line.strip()]
    # Guard against the model returning more or fewer than 2 lines.
    rewrites = rewrites[:2]

    return [query] + rewrites
