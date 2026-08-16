# research_agent

The ingestion side of the Pipeline & Warehouse Pattern Research Assistant —
a companion repo to [damienkedwards.tech](https://damienkedwards.tech), same
shape as [github-activity-pipeline](https://github.com/edamiee/github-activity-pipeline):
a separate repo, scheduled via GitHub Actions, writing into the same shared
Supabase Postgres project the site itself reads from.

Watches Snowflake, Databricks, dbt, Spark, Qlik, Redshift, MS Fabric, and
n8n changelogs, engineering blogs, and release notes; filters out vendor
marketing; turns genuine architectural-pattern items into structured,
dated `research_findings` rows for human review at
`/admin/research-findings` on the site. The full design — why this is a
separate repo, why `research_findings` can't be a dbt materialization the
way this project's sibling pipeline's marts tables are, the status model,
the feedback loop — is written up in damienkedwardstech's
`docs/research-assistant/design.md`.

## Architecture

```
research_sources (config, edited at /admin/research-sources on the site)
      │  src/main.py, hourly via GitHub Actions
      ▼
fetchers.py — rss / github_releases / changelog_scrape
      │
      ▼
research_source_items (raw layer — dedup via unique(source_id, external_id))
      │  classify.py (genuine pattern vs. marketing, Claude tool call)
      ▼
research_findings, status='new' — embedding dedup against recent findings
      │
      ▼
/admin/research-findings on damienkedwardstech — human approves or discards
```

**Why the ingest step doesn't own its schema** (unlike
github-activity-pipeline's `raw`/`staging`/`marts`): `research_sources`,
`research_source_items`, and `research_findings` are defined by
damienkedwardstech's own migration
(`supabase/migrations/0030_research_findings.sql`), not by this repo,
because `research_findings` rows get referenced by UUID from that site's
`content_embeddings` and `content_audit_log` tables and from `posts` — a
table other systems cite by id can't be owned by a script that might ever
`DROP`/recreate it. Run that migration against your Supabase project
before the first `python src/main.py`.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # fill in DATABASE_URL, ANTHROPIC_API_KEY, VOYAGE_API_KEY
python src/main.py
```

Sources are config, not code — add/edit/disable them at
`/admin/research-sources` on the live site (or directly in
`research_sources`), no deploy of this repo required. See
`docs/research-assistant/design.md` §1 for the seed list of vendor
sources this was designed against.

## GitHub Actions setup

Two workflows, mirroring github-activity-pipeline's split:

- `.github/workflows/pipeline.yml` — the actual run, hourly (each source's
  own `poll_cadence_minutes` decides whether it's actually due this hour).
- `.github/workflows/freshness-check.yml` — an independent check, every 6h,
  that the pipeline workflow itself is still active and recently
  successful — catches the case where the pipeline workflow's own
  failure-notification step never runs because the workflow didn't start
  at all.

Repo secrets needed: `DATABASE_URL`, `ANTHROPIC_API_KEY`, `VOYAGE_API_KEY`,
`PIPELINE_GITHUB_TOKEN` (optional, raises the GitHub API rate limit for the
releases fetcher — named to avoid colliding with the reserved `GITHUB_TOKEN`
Actions injects automatically), `TELEGRAM_BOT_TOKEN` and
`TELEGRAM_ADMIN_CHAT_ID` (same bot/chat damienkedwardstech's own admin agent
and github-activity-pipeline already use, for failure notifications).

## What's not built yet

- Only three of the four `source_type`s have adapters with real logic —
  `forum` is a deliberate no-op (see `fetchers.py`'s comment) until a
  specific source needs one; forum shapes vary too much to guess at
  generically.
- The trust-score feedback loop (design.md §10) — the SQL is drafted in the
  design doc but not scheduled anywhere yet.
- No sources are seeded. `research_sources` starts empty; add real
  changelog/RSS/GitHub-releases URLs via `/admin/research-sources` on the
  site rather than guessed ones baked into this repo.
