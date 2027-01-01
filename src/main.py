"""
Orchestrates one pipeline run: poll every due source, classify + summarize
each new raw item, dedup against recent findings, insert survivors as
research_findings rows with status='new' — ready for review at
damienkedwardstech's /admin/research-findings.

Run manually with `python src/main.py`, or scheduled via
.github/workflows/pipeline.yml (every 6h + workflow_dispatch).

Commits per-source rather than once for the whole run: a single Claude API
hiccup partway through a 30-source run shouldn't discard everything fetched
and classified before it.
"""

import os
import re
import sys
import uuid

from dotenv import load_dotenv

import db
import fetchers
from classify import classify_item
from embed import cosine_similarity, embed_texts
from summarize import summarize_item

load_dotenv()

GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN")
DEDUP_THRESHOLD = 0.92  # deliberately tight — same-item detection, not relevance (design.md §3)


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug or "finding"


def fetch_raw_items(source: dict) -> list[dict]:
    if source["source_type"] == "rss":
        return fetchers.fetch_rss(source["url"])
    if source["source_type"] == "github_releases":
        return fetchers.fetch_github_releases(source["url"], GITHUB_TOKEN)
    if source["source_type"] == "changelog_scrape":
        return fetchers.fetch_changelog_scrape(source["url"], source.get("scrape_config"))
    if source["source_type"] == "forum":
        # No generic forum adapter yet — forums vary too much (Discourse
        # RSS, phpBB, vendor-specific) to share one implementation. Treat
        # as a no-op until a specific source needs one, rather than
        # guessing at a shape nothing uses yet.
        return []
    raise ValueError(f"unknown source_type: {source['source_type']}")


def find_duplicate(cur, vendor: str, candidate_text: str) -> str | None:
    """Returns an existing finding id if candidate_text is a near-duplicate
    of a recent finding for this vendor, else None. Dedup runs on the
    *summarized* text, not the raw item — see design.md §3 for why
    title/URL matching at the raw-item layer doesn't hold up."""
    recent = db.get_recent_findings_for_dedup(cur, vendor)
    if not recent:
        return None

    texts = [candidate_text] + [
        f"{f['what_changed']}\n\n{f['why_it_matters']}" for f in recent
    ]
    embeddings = embed_texts(texts, input_type="document")
    candidate_embedding, recent_embeddings = embeddings[0], embeddings[1:]

    for finding, embedding in zip(recent, recent_embeddings):
        if cosine_similarity(candidate_embedding, embedding) >= DEDUP_THRESHOLD:
            return finding["id"]
    return None


def process_item(cur, source: dict, item: dict) -> None:
    content = item.get("raw_content") or ""
    if not content.strip():
        db.mark_item_status(cur, item["id"], "rejected")
        return

    verdict = classify_item(source["vendor"], item.get("title"), content)
    if not verdict["is_genuine_pattern"]:
        db.mark_item_status(cur, item["id"], "rejected")
        return

    summary = summarize_item(source["vendor"], verdict["pattern_category"], item.get("title"), content)
    # .get() with fallbacks rather than assuming every field is always
    # present: tool_choice forcing the schema doesn't guarantee it survives
    # a response truncated by max_tokens mid-JSON on an unusually long item
    # (confirmed happening against the real API, not theoretical) — a
    # truncated finding with an empty stack_components is still useful for
    # human review; a hard crash on that one item isn't.
    title = summary.get("title") or "(untitled finding)"
    what_changed = summary.get("what_changed") or ""
    why_it_matters = summary.get("why_it_matters") or ""
    stack_components = summary.get("stack_components") or []
    candidate_text = f"{what_changed}\n\n{why_it_matters}"

    duplicate_id = find_duplicate(cur, source["vendor"], candidate_text)
    if duplicate_id:
        db.merge_source_into_finding(cur, duplicate_id, item.get("raw_url"), item["id"])
        db.mark_item_status(cur, item["id"], "summarized")
        print(f"  merged into existing finding {duplicate_id}: {title}")
        return

    slug_base = slugify(f"{source['vendor']}-{title}")
    slug = f"{slug_base}-{uuid.uuid4().hex[:6]}"  # collision-proofing without a lookup round-trip

    finding_id = db.insert_finding(
        cur,
        {
            "vendor": source["vendor"],
            "pattern_category": verdict["pattern_category"],
            "slug": slug,
            "title": title,
            "what_changed": what_changed,
            "why_it_matters": why_it_matters,
            "stack_components": stack_components,
            "source_urls": [item["raw_url"]] if item.get("raw_url") else [],
            "source_item_ids": [item["id"]],
            "confidence": verdict["confidence"],
        },
    )
    db.mark_item_status(cur, item["id"], "summarized")
    print(f"  new finding {finding_id}: {title}")


def main() -> None:
    failed_items = 0

    with db.connection() as conn:
        with conn.cursor() as cur:
            due_sources = db.get_due_sources(cur)
        conn.commit()

        print(f"{len(due_sources)} source(s) due for polling")

        for source in due_sources:
            print(f"polling {source['name']} ({source['vendor']}, {source['source_type']})")
            try:
                raw_items = fetch_raw_items(source)
                with conn.cursor() as cur:
                    inserted_count = db.insert_source_items(cur, source["id"], raw_items)
                    db.record_source_poll(cur, source["id"], ok=True, new_item_count=inserted_count)
                conn.commit()
            except Exception as err:  # one dead source shouldn't fail the run
                print(f"  fetch failed: {err}", file=sys.stderr)
                with conn.cursor() as cur:
                    db.record_source_poll(cur, source["id"], ok=False, new_item_count=0)
                conn.commit()
                continue

            with conn.cursor() as cur:
                # Not just this run's newly-inserted rows — every item still
                # 'pending' for this source, so one stuck on a prior failed
                # run (bad key, timeout) gets retried here too. See
                # db.get_pending_items()'s docstring.
                pending_items = db.get_pending_items(cur, source["id"])
            conn.commit()

            print(f"  {inserted_count} new item(s), {len(pending_items)} pending to process")
            for item in pending_items:
                try:
                    with conn.cursor() as cur:
                        process_item(cur, source, item)
                    conn.commit()
                except Exception as err:  # one bad item shouldn't lose the rest of the source
                    conn.rollback()
                    failed_items += 1
                    print(f"  item {item['id']} failed: {err}", file=sys.stderr)

    # Exit non-zero only after every source has been processed, so the
    # workflow's Telegram alert fires. Failed items stay 'pending' and retry.
    if failed_items:
        sys.exit(f"{failed_items} item(s) failed; see errors above")

    print("done")


if __name__ == "__main__":
    main()
