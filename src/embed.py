"""
Thin Voyage AI embeddings wrapper — same provider and model family
damienkedwardstech's own src/lib/voyage.ts uses for RAG, reused here purely
for the embedding-based dedup check in design.md §3 (this pipeline doesn't
write to content_embeddings itself; that only ever happens for approved
findings, via the site's own reindexContentEmbeddings()).
"""

import math
import os

import requests

VOYAGE_API_KEY = os.environ["VOYAGE_API_KEY"]
MODEL = "voyage-4"


def embed_texts(texts: list[str], input_type: str = "document") -> list[list[float]]:
    res = requests.post(
        "https://api.voyageai.com/v1/embeddings",
        headers={"authorization": f"Bearer {VOYAGE_API_KEY}"},
        json={"input": texts, "model": MODEL, "input_type": input_type},
        timeout=30,
    )
    res.raise_for_status()
    data = res.json()["data"]
    return [item["embedding"] for item in sorted(data, key=lambda d: d["index"])]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)
