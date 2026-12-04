"""Evaluation run: treat tickets created AFTER the historical cutoff as "new", search each one
against the stored historical tickets, and keep the top-k for manual review.

New tickets are stored in `new_issues` / `new_matches`, never in the historical table, so they
are never search candidates themselves. Query vectors and matches are kept per model
(new_issue_embeddings, new_matches.model), so runs with different models do not overwrite each other.

Jira access is read-only (GET search only), exactly like `ingest`.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

import psycopg

from . import db
from .config import Settings, quote_list
from .embedder import Embedder
from .ingest import fields_to_fetch, parse_issue
from .jira_client import ReadOnlyJiraClient

log = logging.getLogger(__name__)


@dataclass
class EvalRun:
    since: date
    until: date | None
    jql: str
    fetched: int = 0
    embedded: int = 0
    unchanged: int = 0
    by_status: dict[str, int] = field(default_factory=dict)
    skipped: list[tuple[str, str]] = field(default_factory=list)
    jira_ids: list[str] = field(default_factory=list)


def default_since(settings: Settings) -> date:
    return settings.jira_created_on_or_before + timedelta(days=1)


def build_eval_jql(settings: Settings, since: date, until: date | None = None,
                   statuses: list[str] | None = None) -> str:
    """New tickets created on/after `since` (and on/before `until`), any status unless `statuses` given."""
    jql = f'project = "{settings.jira_project_key}" AND created >= "{since.isoformat()}"'
    if until:
        jql += f' AND created < "{(until + timedelta(days=1)).isoformat()}"'
    if statuses:
        jql += f" AND status IN ({quote_list(statuses)})"
    return jql + " ORDER BY created ASC, key ASC"


def run_eval(
    settings: Settings,
    client: ReadOnlyJiraClient,
    conn: psycopg.Connection,
    embedder: Embedder,
    product_field_id: str,
    since: date,
    until: date | None = None,
    statuses: list[str] | None = None,
    top_k: int = 3,
) -> EvalRun:
    jql = build_eval_jql(settings, since, until, statuses)
    run = EvalRun(since=since, until=until, jql=jql)
    log.info("New-ticket JQL: %s", jql)

    # 1. fetch (read-only)
    parsed: list[db.IssueRecord] = []
    seen: set[str] = set()
    for issues, _ in client.iter_search_pages(jql, fields_to_fetch(product_field_id), None, settings.jira_page_size):
        for issue in issues:
            key = issue.get("key", "?")
            if key in seen:
                continue
            seen.add(key)
            p = parse_issue(issue, product_field_id, settings)
            if p.record is None:
                run.skipped.append((key, p.skip_reason or "unknown"))
                continue
            parsed.append(p.record)
            st = p.record.status or "(none)"
            run.by_status[st] = run.by_status.get(st, 0) + 1
    run.fetched = len(parsed) + len(run.skipped)
    log.info("Fetched %d new tickets (%d skipped): %s", run.fetched, len(run.skipped),
             ", ".join(f"{k} {v}" for k, v in sorted(run.by_status.items(), key=lambda kv: -kv[1])))

    # guard: a new ticket must not also be a search candidate
    overlap = set(db.existing_hashes(conn, [r.jira_id for r in parsed]))
    if overlap:
        log.warning("%d new tickets are also in the historical table and will be excluded from their own "
                    "results: %s", len(overlap), ", ".join(sorted(overlap)[:10]))

    # 2. embed (query mode, same as `search`) with this model, skipping unchanged tickets
    model = settings.model.key
    stored = db.embedding_hashes(conn, model, [r.jira_id for r in parsed], table="new_issue_embeddings")
    to_embed = [r for r in parsed if stored.get(r.jira_id) != r.content_hash]
    for i, rec in enumerate(to_embed, 1):
        rec.embedding = embedder.embed_query(rec.embedded_text)
        if i % 10 == 0 or i == len(to_embed):
            log.info("[%s] embedded %d / %d new tickets", model, i, len(to_embed))
    with conn.transaction():
        for rec in parsed:
            db.upsert_new_issue(conn, rec)
        for rec in to_embed:
            db.save_embedding(conn, model, rec.jira_id, rec.content_hash, rec.embedding, table="new_issue_embeddings")
    run.embedded, run.unchanged = len(to_embed), len(parsed) - len(to_embed)

    # 3. search each against the historical tickets (same model), store top-k
    run.jira_ids = [r.jira_id for r in parsed]
    cov = db.model_coverage(conn, model)
    if cov["embedded"] < cov["total"] or cov["outdated"]:
        log.warning("[%s] only %d of %d historical tickets have an up-to-date embedding - run "
                    "`notbug reembed --model %s` first for complete results.",
                    model, cov["embedded"] - cov["outdated"], cov["total"], model)
    with conn.transaction():
        for row in db.new_issues(conn, run.jira_ids, model=model):
            matches = db.similar_issues(conn, model, row["embedding"], top_k=top_k, exclude_jira_id=row["jira_id"])
            db.save_new_matches(conn, model, row["jira_id"], matches)
    log.info("[%s] stored top-%d matches for %d tickets", model, top_k, len(run.jira_ids))
    return run


def load_report_rows(conn: psycopg.Connection, jira_ids: list[str], model: str) -> list[dict[str, Any]]:
    """One dict per new ticket with its ordered matches for `model` (joined with historical data)."""
    tickets = db.new_issues(conn, jira_ids)
    matches = conn.execute(
        f"""
        SELECT m.jira_id, m.rank, m.match_jira_id, m.similarity,
               h.product, h.status, h.summary, h.description
        FROM new_matches m JOIN {db.ISSUES_TABLE} h ON h.jira_id = m.match_jira_id
        WHERE m.model = %s AND m.jira_id = ANY(%s) ORDER BY m.jira_id, m.rank
        """,
        (model, jira_ids),
    ).fetchall()
    by_ticket: dict[str, list[dict[str, Any]]] = {}
    for m in matches:
        by_ticket.setdefault(m["jira_id"], []).append(m)
    for t in tickets:
        t["matches"] = by_ticket.get(t["jira_id"], [])
    return tickets
