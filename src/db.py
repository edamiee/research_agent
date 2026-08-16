"""
Shared Postgres access for the pipeline-research-agent. Connects to the same
Supabase project damienkedwardstech itself uses (DATABASE_URL should be that
project's direct Postgres connection string, not a Supabase REST/service-role
key — this talks to Postgres directly, same as github-activity-pipeline's
ingest.py does).

Owns no schema of its own: research_sources / research_source_items /
research_findings are defined and migrated by the damienkedwardstech repo
(supabase/migrations/0030_research_findings.sql) — this script only reads
and writes rows in tables it doesn't create. See that migration's comment
for why research_findings specifically must never be dropped/recreated by
this pipeline the way github-activity-pipeline's dbt marts tables are.
"""

import os
from contextlib import contextmanager
from datetime import datetime, timezone

import psycopg2
import psycopg2.extras

# Without this, uuid columns round-trip as plain strings — fine for most
# uses here, but merge_source_into_finding()'s array_append into a uuid[]
# column is more reliable with psycopg2 doing real UUID adaptation both
# ways rather than relying on implicit string casts.
psycopg2.extras.register_uuid()

DATABASE_URL = os.environ["DATABASE_URL"]


@contextmanager
def connection():
    conn = psycopg2.connect(DATABASE_URL)
    conn.autocommit = False
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def get_due_sources(cur) -> list[dict]:
    """Sources that are enabled and past their poll cadence (or never
    polled). The per-source cadence check happens here, in SQL, rather than
    in Python, so a source added via /admin/research-sources with a custom
    cadence is respected without any code change — see design.md §1/§2."""
    cur.execute(
        """
        select id, vendor, name, source_type, url, scrape_config, poll_cadence_minutes
        from research_sources
        where enabled
          and (
            last_polled_at is null
            or last_polled_at < now() - (poll_cadence_minutes || ' minutes')::interval
          )
        order by last_polled_at nulls first
        """
    )
    cols = [c.name for c in cur.description]
    return [dict(zip(cols, row)) for row in cur.fetchall()]


def record_source_poll(cur, source_id: str, ok: bool, new_item_count: int) -> None:
    now = datetime.now(timezone.utc)
    if ok:
        cur.execute(
            """
            update research_sources
            set last_polled_at = %s,
                last_item_at = case when %s > 0 then %s else last_item_at end,
                consecutive_failures = 0
            where id = %s
            """,
            (now, new_item_count, now, source_id),
        )
    else:
        # A scraper breaking (vendor redesigned their docs site) is a source
        # health problem, not a pipeline failure — bump the counter rather
        # than raising, so one bad source never blocks the rest of the run.
        cur.execute(
            """
            update research_sources
            set last_polled_at = %s, consecutive_failures = consecutive_failures + 1
            where id = %s
            """,
            (now, source_id),
        )


def insert_source_items(cur, source_id: str, items: list[dict]) -> int:
    """Upserts raw items on (source_id, external_id) — that unique
    constraint IS the dedup check (see design.md §2). Returns a count only;
    callers should use get_pending_items() to decide what to process, not
    this function's return value (see that function's docstring for why)."""
    if not items:
        return 0

    inserted = 0
    for item in items:
        cur.execute(
            """
            insert into research_source_items (source_id, external_id, title, raw_url, raw_content)
            values (%s, %s, %s, %s, %s)
            on conflict (source_id, external_id) do nothing
            returning id
            """,
            (source_id, item["external_id"], item.get("title"), item.get("raw_url"), item.get("raw_content")),
        )
        if cur.fetchone():
            inserted += 1
    return inserted


def get_pending_items(cur, source_id: str, limit: int = 50) -> list[dict]:
    """Every item still status='pending' for this source — not just ones
    fetched this run. Processing only the return value of
    insert_source_items() was a real bug: an item that fails classify()
    (a bad API key, a transient timeout) stays 'pending' forever, since the
    unique(source_id, external_id) constraint means it's never "new" again
    on a future fetch — on conflict do nothing means it's silently skipped
    by insert_source_items() every time after the first. Querying pending
    status directly, independent of what was just fetched, is what actually
    guarantees a stuck item gets retried the next time its source runs."""
    cur.execute(
        """
        select id, source_id, external_id, title, raw_url, raw_content
        from research_source_items
        where source_id = %s and status = 'pending'
        order by fetched_at asc
        limit %s
        """,
        (source_id, limit),
    )
    cols = [c.name for c in cur.description]
    return [dict(zip(cols, row)) for row in cur.fetchall()]


def mark_item_status(cur, item_id: str, status: str) -> None:
    assert status in ("pending", "rejected", "summarized")
    cur.execute("update research_source_items set status = %s where id = %s", (status, item_id))


def get_recent_findings_for_dedup(cur, vendor: str, days: int = 14) -> list[dict]:
    """Candidates for the embedding-based dedup check in §3 — same vendor,
    any status (a finding an admin already discarded as a duplicate is still
    a duplicate if it resurfaces from a second source)."""
    cur.execute(
        """
        select id, title, what_changed, why_it_matters, source_urls, source_item_ids
        from research_findings
        where vendor = %s and found_at > now() - (%s || ' days')::interval
        """,
        (vendor, days),
    )
    cols = [c.name for c in cur.description]
    return [dict(zip(cols, row)) for row in cur.fetchall()]


def merge_source_into_finding(cur, finding_id: str, source_url: str | None, source_item_id: str) -> None:
    """A duplicate finding from a second source doesn't create a new row —
    it appends its URL/provenance to the existing one (design.md §3)."""
    cur.execute(
        """
        update research_findings
        set source_urls = case
              when %s is not null and not (%s = any(source_urls))
              then array_append(source_urls, %s)
              else source_urls
            end,
            source_item_ids = array_append(source_item_ids, %s)
        where id = %s
        """,
        (source_url, source_url, source_url, source_item_id, finding_id),
    )


def insert_finding(cur, finding: dict) -> str:
    cur.execute(
        """
        insert into research_findings
          (vendor, pattern_category, slug, title, what_changed, why_it_matters,
           stack_components, source_urls, source_item_ids, confidence)
        values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        returning id
        """,
        (
            finding["vendor"],
            finding["pattern_category"],
            finding["slug"],
            finding["title"],
            finding["what_changed"],
            finding["why_it_matters"],
            finding["stack_components"],
            finding["source_urls"],
            finding["source_item_ids"],
            finding.get("confidence"),
        ),
    )
    return cur.fetchone()[0]
