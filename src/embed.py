"""
Thin Voyage AI embeddings wrapper — same provider and model family
damienkedwardstech's own src/lib/voyage.ts uses for RAG, reused here purely
for the embedding-based dedup check in design.md §3 (this pipeline doesn't
write to content_embeddings itself; that only ever happens for approved
findings, via the site's own reindexContentEmbeddings()).
"""

import math
import os
import time

import requests

VOYAGE_API_KEY = os.environ["VOYAGE_API_KEY"]
MODEL = "voyage-4"
MAX_RETRIES = 5


def embed_texts(texts: list[str], input_type: str = "document") -> list[list[float]]:
    """One dedup check (find_duplicate() in main.py) embeds the candidate
    finding plus every recent same-vendor finding in a single call, but a
    source with a big backlog of pending items means many such calls back
    to back in one run — enough to hit Voyage's per-minute rate limit in
    practice (confirmed against the real API, not theoretical). Retries
    with the API's own Retry-After header when present, otherwise
    exponential backoff, rather than failing the item outright."""
    for attempt in range(MAX_RETRIES):
        res = requests.post(
            "https://api.voyageai.com/v1/embeddings",
            headers={"authorization": f"Bearer {VOYAGE_API_KEY}"},
            json={"input": texts, "model": MODEL, "input_type": input_type},
            timeout=30,
        )
        if res.status_code == 429 and attempt < MAX_RETRIES - 1:
            wait = float(res.headers.get("retry-after", 2**attempt))
            time.sleep(wait)
            continue
        res.raise_for_status()
        data = res.json()["data"]
        return [item["embedding"] for item in sorted(data, key=lambda d: d["index"])]
    raise RuntimeError("embed_texts: exhausted retries against Voyage's rate limit")


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)
