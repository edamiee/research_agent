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

# Voyage's limits without a payment method: 3 requests and 10K tokens a
# minute. One request every 21s, each kept to roughly 3K tokens, fits both.
# With a payment method on file, set MIN_INTERVAL_SECONDS to 0.
MIN_INTERVAL_SECONDS = 21
MAX_BATCH_CHARS = 9000  # conservative: about 3 characters per token

_cache: dict[tuple[str, str], list[float]] = {}
_last_request_at: float | None = None


def embed_texts(texts: list[str], input_type: str = "document") -> list[list[float]]:
    """Each dedup check (find_duplicate() in main.py) compares a candidate
    with every recent same-vendor finding, so most texts repeat from one
    call to the next. Caching them for the run means each is sent once."""
    missing = [t for t in dict.fromkeys(texts) if (input_type, t) not in _cache]
    batch: list[str] = []
    for text in missing:
        if batch and sum(map(len, batch)) + len(text) > MAX_BATCH_CHARS:
            _embed_batch(batch, input_type)
            batch = []
        batch.append(text)
    if batch:
        _embed_batch(batch, input_type)
    return [_cache[(input_type, t)] for t in texts]


def _embed_batch(batch: list[str], input_type: str) -> None:
    global _last_request_at
    for attempt in range(MAX_RETRIES):
        if _last_request_at is not None:
            time.sleep(max(0, _last_request_at + MIN_INTERVAL_SECONDS - time.monotonic()))
        _last_request_at = time.monotonic()
        res = requests.post(
            "https://api.voyageai.com/v1/embeddings",
            headers={"authorization": f"Bearer {VOYAGE_API_KEY}"},
            json={"input": batch, "model": MODEL, "input_type": input_type},
            timeout=30,
        )
        if res.status_code == 429 and attempt < MAX_RETRIES - 1:
            time.sleep(float(res.headers.get("retry-after", 2**attempt)))
            continue
        res.raise_for_status()
        for item in res.json()["data"]:
            _cache[(input_type, batch[item["index"]])] = item["embedding"]
        return


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)
