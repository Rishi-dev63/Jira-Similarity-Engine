"""Resumable, idempotent ingestion of historical issues (Jira -> local pgvector).

Which issues: settings.build_jql() - the configured statuses, created on or before the cutoff.
Which model: settings.model (EMBEDDING_MODEL or --model). Text is stored once; each model's
vectors are stored in issue_embeddings, so ingesting with a second model keeps the first one's.
"""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import psycopg

from . import db
from .clean import CLEANING_VERSION, build_embed_text
from .config import Settings
from .embedder import Embedder
from .jira_client import JiraBadRequest, ReadOnlyJiraClient
from .text import adf_to_text, field_value_to_text

log = logging.getLogger(__name__)


@dataclass
class ParsedIssue:
    record: db.IssueRecord | None
    embed_text: str | None
    skip_reason: str | None = None


@dataclass
class IngestResult:
    pages: int = 0
    seen: int = 0
    embedded: int = 0
    unchanged: int = 0
    skipped: int = 0
    duplicates: int = 0
    resumed: bool = False
    completed: bool = False
    stale: list[str] | None = None  # stored rows the completed run no longer returned


def run_key_for(jql: str, product_field_id: str, model: str) -> str:  # model = preset key
    return hashlib.sha256(f"{jql}|{product_field_id}|{model}".encode()).hexdigest()[:16]


def parse_jira_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    for fmt in ("%Y-%m-%dT%H:%M:%S.%f%z", "%Y-%m-%dT%H:%M:%S%z"):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    log.debug("Unparseable Jira datetime %r", value)
    return None


def parse_issue(issue: dict[str, Any], product_field_id: str, settings: Settings,
                rca_field_id: str | None = None) -> ParsedIssue:
    key = issue.get("key")
    fields = issue.get("fields") or {}
    if not key:
        return ParsedIssue(None, None, "issue without key")

    description = adf_to_text(fields.get("description"))
    summary = (fields.get("summary") or "").strip()
    source, embed_text = build_embed_text(summary, description)
    if not embed_text:
        return ParsedIssue(None, None, "empty summary and description")

    record = db.IssueRecord(
        jira_id=key,
        summary=summary,
        description=description,
        product=field_value_to_text(fields.get(product_field_id)),
        status=(fields.get("status") or {}).get("name"),
        created_at=parse_jira_datetime(fields.get("created")),
        jira_updated_at=parse_jira_datetime(fields.get("updated")),
        embedded_source=source,
        embedded_text=embed_text,
        content_hash=text_hash(source, embed_text),
        rca=field_value_to_text(fields.get(rca_field_id)) if rca_field_id else None,
    )
    return ParsedIssue(record, embed_text)


def text_hash(source: str, embed_text: str) -> str:
    """Changes whenever the embedded text or the cleaning rules change (independent of the model).
    An embedding is up to date when its text_hash equals the ticket's content_hash."""
    return hashlib.sha256(f"{CLEANING_VERSION}\n{source}\n{embed_text}".encode()).hexdigest()


@dataclass
class ReembedResult:
    total: int = 0
    embedded: int = 0
    unchanged: int = 0
    skipped: int = 0


def run_reembed(
    settings: Settings,
    conn: psycopg.Connection,
    embedder: Embedder,
    batch_size: int = 32,
    force: bool = False,
) -> ReembedResult:
    """Build or refresh settings.model's embeddings from the text already stored locally.
    Makes NO Jira calls - use it to add a second model without fetching again, or after the
    cleaning rules change. Resumable: up-to-date vectors are skipped, each batch commits on its own."""
    model = settings.model.key
    rows = db.all_issue_texts(conn)
    result = ReembedResult(total=len(rows))
    have = db.embedding_hashes(conn, model, (r["jira_id"] for r in rows))
    pending: list[tuple[str, str, str, str]] = []  # (jira_id, source, text, hash)
    for row in rows:
        source, text = build_embed_text(row["summary"], row["description"])
        if not text:
            result.skipped += 1
            log.warning("%s has no summary or description; skipped", row["jira_id"])
            continue
        h = text_hash(source, text)
        if h != row["content_hash"] or text != row["embedded_text"]:
            db.update_text(conn, row["jira_id"], source, text, h)   # cleaning rules changed
        if not force and have.get(row["jira_id"]) == h:
            result.unchanged += 1
            continue
        pending.append((row["jira_id"], source, text, h))

    log.info("[%s] embedding %d of %d issues (%d already up to date).", model, len(pending), result.total,
             result.unchanged)
    for start in range(0, len(pending), batch_size):
        batch = pending[start:start + batch_size]
        vectors = embedder.embed_documents([t for _, _, t, _ in batch])
        with conn.transaction():
            for (jira_id, _, _, h), vec in zip(batch, vectors):
                db.save_embedding(conn, model, jira_id, h, vec)
        result.embedded += len(batch)
        log.info("[%s] embedded %d / %d", model, result.embedded, len(pending))
    return result


def fields_to_fetch(product_field_id: str, rca_field_id: str | None = None) -> list[str]:
    return ["summary", "description", "status", "created", "updated", product_field_id] + \
        ([rca_field_id] if rca_field_id else [])


@dataclass
class PageResult:
    embedded: int = 0
    unchanged: int = 0
    skipped: list[tuple[str, str]] = field(default_factory=list)
    duplicates: int = 0


def store_issues(
    settings: Settings,
    conn: psycopg.Connection,
    embedder: Embedder,
    issues: list[dict[str, Any]],
    product_field_id: str,
    rca_field_id: str | None,
    seen: set[str],
    in_transaction=None,
    from_sync: bool = False,
) -> PageResult:
    """Parse one page of Jira issues, embed new/changed ones with settings.model, and store text,
    metadata, RCA and vectors in ONE transaction (`in_transaction(conn, result)` runs inside it,
    e.g. to save a checkpoint). Shared by the full ingest and the nightly sync."""
    res = PageResult()
    records: list[tuple[db.IssueRecord, str]] = []
    for issue in issues:
        key = issue.get("key", "?")
        if key in seen:
            res.duplicates += 1
            continue
        seen.add(key)
        try:
            parsed = parse_issue(issue, product_field_id, settings, rca_field_id)
        except Exception as exc:  # malformed issue payload: record it, keep going
            log.exception("Failed to parse %s", key)
            res.skipped.append((key, f"parse error: {exc}"))
            continue
        if parsed.record is None:
            res.skipped.append((key, parsed.skip_reason or "unknown"))
        else:
            records.append((parsed.record, parsed.embed_text or ""))

    model = settings.model.key
    stored = db.embedding_hashes(conn, model, (r.jira_id for r, _ in records))
    to_embed = [(r, t) for r, t in records if stored.get(r.jira_id) != r.content_hash]
    if to_embed:
        for (rec, _), vec in zip(to_embed, embedder.embed_documents([t for _, t in to_embed])):
            rec.embedding = vec
    res.embedded, res.unchanged = len(to_embed), len(records) - len(to_embed)

    with conn.transaction():
        for rec, _ in records:                   # text + metadata + RCA (refreshed every run)
            db.upsert_issue(conn, rec, update_rca=rca_field_id is not None, from_sync=from_sync)
        for rec, _ in to_embed:                  # vectors for this model only
            db.save_embedding(conn, model, rec.jira_id, rec.content_hash, rec.embedding)
        for key, reason in res.skipped:
            db.record_skip(conn, key, reason)
        if in_transaction:
            in_transaction(conn, res)
    return res


def run_ingest(
    settings: Settings,
    client: ReadOnlyJiraClient,
    conn: psycopg.Connection,
    embedder: Embedder,
    product_field_id: str,
    restart: bool = False,
    limit: int | None = None,
    rca_field_id: str | None = None,
) -> IngestResult:
    jql = settings.build_jql()
    run_key = run_key_for(jql, product_field_id, settings.model.key)
    result = IngestResult()
    fields = fields_to_fetch(product_field_id, rca_field_id)

    state = db.get_state(conn, run_key)
    start_token: str | None = None
    if not restart and state and state["status"] != "completed" and state["next_page_token"]:
        start_token = state["next_page_token"]
        result.resumed = True
        db.mark_resumed(conn, run_key)
        log.info(
            "Resuming previous run: %d pages / %d issues already processed.",
            state["pages_done"], state["issues_seen"],
        )
    else:
        db.start_state(conn, run_key, jql, settings.model.key)
        log.info("Starting full ingestion with model %s.", settings.model.key)
    log.info("JQL: %s", jql)

    seen_in_run: set[str] = set()
    try:
        try:
            _ingest_pages(settings, client, conn, embedder, product_field_id, rca_field_id, run_key, jql,
                          fields, start_token, result, seen_in_run, limit)
        except JiraBadRequest as exc:
            if not result.resumed or result.pages > 0:
                raise
            # The saved nextPageToken was rejected (tokens can expire). Restart from page 1;
            # issues already stored are detected by content hash and NOT re-embedded.
            log.warning("Saved page token rejected by Jira (%s). Restarting from the first page; "
                        "already-stored issues will be skipped.", exc)
            db.start_state(conn, run_key, jql, settings.model.key)
            result.resumed = False
            _ingest_pages(settings, client, conn, embedder, product_field_id, rca_field_id, run_key, jql,
                          fields, None, result, seen_in_run, limit)
    except KeyboardInterrupt:
        db.finish_state(conn, run_key, "interrupted", "Interrupted by user")
        log.warning("Interrupted. Progress is saved; run `ingest` again to resume.")
        raise
    except Exception as exc:
        db.finish_state(conn, run_key, "failed", f"{type(exc).__name__}: {exc}")
        raise

    if result.completed:
        db.finish_state(conn, run_key, "completed")
        state = db.get_state(conn, run_key)
        result.stale = db.stale_rows(conn, state["started_at"]) if state else []
        if result.stale:
            log.warning("%d stored issues were not returned by this run's JQL (status or date no longer "
                        "matches); they are still searchable: %s", len(result.stale), ", ".join(result.stale[:15]))
    else:
        db.finish_state(conn, run_key, "interrupted", f"Stopped after --limit {limit}")
    return result


def _ingest_pages(
    settings: Settings,
    client: ReadOnlyJiraClient,
    conn: psycopg.Connection,
    embedder: Embedder,
    product_field_id: str,
    rca_field_id: str | None,
    run_key: str,
    jql: str,
    fields: list[str],
    start_token: str | None,
    result: IngestResult,
    seen_in_run: set[str],
    limit: int | None,
) -> None:
    for issues, next_token in client.iter_search_pages(jql, fields, start_token, settings.jira_page_size):
        # One transaction per page: data + checkpoint commit together, so a crash at any
        # point leaves the DB consistent and resume restarts at the first unsaved page.
        def checkpoint(c, page: PageResult, issues=issues, next_token=next_token):
            db.checkpoint(c, run_key, next_token, len(issues), page.embedded, page.unchanged, len(page.skipped))

        page = store_issues(settings, conn, embedder, issues, product_field_id, rca_field_id, seen_in_run,
                            in_transaction=checkpoint)
        result.pages += 1
        result.seen += len(issues)
        result.embedded += page.embedded
        result.unchanged += page.unchanged
        result.skipped += len(page.skipped)
        result.duplicates += page.duplicates
        log.info(
            "Page %d: %d issues (%d new/changed embedded, %d unchanged, %d skipped, %d duplicate) - total %d",
            result.pages, len(issues), page.embedded, page.unchanged, len(page.skipped), page.duplicates, result.seen,
        )
        for key, reason in page.skipped:
            log.info("  skipped %s: %s", key, reason)

        if next_token is None:
            result.completed = True
            return
        if limit is not None and result.seen >= limit:
            log.info("Reached --limit %d; stopping. Run again to continue.", limit)
            return
