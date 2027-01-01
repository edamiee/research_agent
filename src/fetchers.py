"""
Three scoped fetchers, one per research_sources.source_type (design.md §2).
Each returns a list of {external_id, title, raw_url, raw_content} dicts —
db.insert_source_items() handles dedup via the (source_id, external_id)
unique constraint, so a fetcher never needs to know what's already been seen.

Best-effort throughout: a single source failing (dead feed, redesigned
docs page, rate limit) returns [] / raises, and main.py's per-source
try/except plus db.record_source_poll()'s consecutive_failures counter
turn that into a source-health signal rather than a whole-run failure.
"""

import hashlib
import re
import time

import feedparser
import requests
from bs4 import BeautifulSoup

GITHUB_API = "https://api.github.com"
MAX_RSS_ITEMS = 25  # some feeds carry years of history; every new item costs a Claude call


def fetch_rss(url: str) -> list[dict]:
    # Fetched with requests because feedparser.parse(url) hides HTTP and
    # network errors, making a blocked feed look like a healthy empty one.
    res = requests.get(url, headers={"user-agent": "pipeline-research-agent/1.0"}, timeout=20)
    res.raise_for_status()
    parsed = feedparser.parse(res.content)
    if parsed.bozo and not parsed.entries:
        raise ValueError(f"not a readable feed: {parsed.bozo_exception}")

    # Stable sort: undated entries go last, in feed order.
    entries = sorted(
        parsed.entries,
        key=lambda e: tuple(e.get("published_parsed") or e.get("updated_parsed") or ()),
        reverse=True,
    )
    items = []
    for entry in entries[:MAX_RSS_ITEMS]:
        external_id = entry.get("id") or entry.get("link") or entry.get("title", "")
        raw_content = entry.get("summary") or entry.get("description") or ""
        items.append(
            {
                "external_id": external_id,
                "title": entry.get("title"),
                "raw_url": entry.get("link"),
                "raw_content": raw_content,
            }
        )
    return items


def _parse_owner_repo(url: str) -> tuple[str, str] | None:
    match = re.search(r"github\.com/([^/]+)/([^/?#]+)", url)
    if not match:
        return None
    return match.group(1), match.group(2).removesuffix(".git")


def fetch_github_releases(url: str, github_token: str | None = None) -> list[dict]:
    """`url` is a github.com/{owner}/{repo} URL — the actual API endpoint
    is derived from it, same parsing github-activity.ts's
    parseOwnerRepo() does on the site side."""
    parsed = _parse_owner_repo(url)
    if not parsed:
        return []
    owner, repo = parsed

    headers = {"accept": "application/vnd.github+json"}
    if github_token:
        headers["authorization"] = f"Bearer {github_token}"

    res = requests.get(
        f"{GITHUB_API}/repos/{owner}/{repo}/releases", headers=headers, params={"per_page": 20}
    )
    if res.status_code == 403 and "rate limit" in res.text.lower():
        reset_at = int(res.headers.get("x-ratelimit-reset", time.time() + 60))
        wait = max(0, reset_at - int(time.time())) + 1
        time.sleep(wait)
        res = requests.get(
            f"{GITHUB_API}/repos/{owner}/{repo}/releases", headers=headers, params={"per_page": 20}
        )
    res.raise_for_status()

    return [
        {
            "external_id": r["tag_name"],
            "title": r.get("name") or r["tag_name"],
            "raw_url": r.get("html_url"),
            "raw_content": r.get("body") or "",
        }
        for r in res.json()
        if not r.get("draft")
    ]


def fetch_changelog_scrape(url: str, scrape_config: dict | None) -> list[dict]:
    """Fallback for sources with no clean feed. scrape_config (jsonb on
    research_sources) is expected to carry:
      item_selector   CSS selector for each entry's container
      title_selector  CSS selector for the title, relative to the item (optional)
      link_selector   CSS selector for an <a> to link to, relative to the item (optional)
    No natural id exists for scraped HTML, so external_id is a hash of the
    entry's text — meaning an edit to existing copy (not just a new entry)
    will re-surface as "new" and go through classification again. That's a
    deliberate trade-off for a fallback path: better to occasionally
    re-review an edited entry than to silently miss it.
    """
    config = scrape_config or {}
    item_selector = config.get("item_selector")
    if not item_selector:
        return []

    res = requests.get(url, headers={"user-agent": "pipeline-research-agent/1.0"}, timeout=20)
    res.raise_for_status()
    soup = BeautifulSoup(res.text, "html.parser")

    items = []
    for el in soup.select(item_selector):
        text = el.get_text(separator=" ", strip=True)
        if not text:
            continue
        title_el = el.select_one(config["title_selector"]) if config.get("title_selector") else None
        link_el = el.select_one(config["link_selector"]) if config.get("link_selector") else el.find("a")
        href = link_el.get("href") if link_el else None
        raw_url = requests.compat.urljoin(url, href) if href else url

        items.append(
            {
                "external_id": hashlib.sha256(text.encode()).hexdigest(),
                "title": (title_el.get_text(strip=True) if title_el else text[:120]),
                "raw_url": raw_url,
                "raw_content": text,
            }
        )
    return items
