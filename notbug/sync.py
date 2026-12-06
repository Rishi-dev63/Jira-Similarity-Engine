"""Nightly sync: add CS tickets whose RCA is filled to the searchable history.

Each night (SYNC_TIME in SYNC_TIMEZONE, default 23:30 Asia/Kolkata) the scheduler fetches - read-only -
every CS ticket UPDATED since the last successful run whose RCA field is not empty, and stores it in
historical_issues with its RCA and its embedding (only new or changed text is embedded).

Jira cannot filter on "the RCA changed today", so the job selects tickets updated in the window that
have an RCA. The window starts at the last successful run (minus a 1-hour overlap) and is expressed
in relative minutes (`updated >= -Nm`), so it does not depend on the Jira user's time zone. If the
container was down for days, the next run simply covers the whole gap.
"""
from __future__ import annotations

import gc
import logging
import math
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import psycopg

from . import db
from .config import Settings
from .embedder import Embedder
from .ingest import fields_to_fetch, store_issues
from .jira_client import ReadOnlyJiraClient

log = logging.getLogger(__name__)

JOB = "nightly-rca"
OVERLAP_MINUTES = 60
RETRY_DELAYS_MINUTES = (15, 60)       # after a failed nightly run, try again after 15 min, then 60 min


@dataclass
class SyncResult:
    jql: str
    window: str
    fetched: int = 0
    embedded: int = 0
    unchanged: int = 0
    skipped: list[tuple[str, str]] = field(default_factory=list)
    duplicates: int = 0


def rca_jql_ref(rca_field_id: str, configured_name: str) -> str:
    """customfield_12345 -> cf[12345] (unambiguous in JQL), otherwise the quoted field name."""
    if rca_field_id.startswith("customfield_"):
        return f"cf[{rca_field_id.split('_', 1)[1]}]"
    return '"' + configured_name.replace('"', '\\"') + '"'


def sync_window(conn: psycopg.Connection, settings: Settings, now: datetime,
                since: date | None = None) -> tuple[str, str]:
    """(jql_condition, human description) for the tickets to fetch."""
    if since is not None:
        return f'updated >= "{since.isoformat()}"', f"updated on/after {since.isoformat()} (manual)"
    state = db.get_sync_state(conn, JOB)
    last = state["last_success_started_at"] if state else None
    if last is None:
        first = settings.sync_initial_since
        return f'updated >= "{first.isoformat()}"', f"updated on/after {first.isoformat()} (first run)"
    minutes = math.ceil((now - last).total_seconds() / 60) + OVERLAP_MINUTES
    return f"updated >= -{minutes}m", f"updated in the last {minutes} min (since last success {last:%Y-%m-%d %H:%M %Z})"


def build_sync_jql(settings: Settings, rca_field_id: str, condition: str) -> str:
    return (f'project = "{settings.jira_project_key}" AND {condition} AND '
            f"{rca_jql_ref(rca_field_id, settings.jira_rca_field)} is not EMPTY ORDER BY updated ASC, key ASC")


def run_sync(
    settings: Settings,
    client: ReadOnlyJiraClient,
    conn: psycopg.Connection,
    embedder: Embedder,
    product_field_id: str,
    rca_field_id: str,
    since: date | None = None,
    now: datetime | None = None,
) -> SyncResult:
    started = now or datetime.now(timezone.utc)
    condition, window = sync_window(conn, settings, started, since)
    jql = build_sync_jql(settings, rca_field_id, condition)
    result = SyncResult(jql=jql, window=window)
    log.info("[sync] %s | model %s | JQL: %s", window, settings.model.key, jql)
    db.save_sync_state(conn, JOB, started, "running")
    seen: set[str] = set()
    try:
        fields = fields_to_fetch(product_field_id, rca_field_id)
        for issues, _ in client.iter_search_pages(jql, fields, None, settings.jira_page_size):
            page = store_issues(settings, conn, embedder, issues, product_field_id, rca_field_id, seen,
                                from_sync=True)
            result.fetched += len(issues)
            result.embedded += page.embedded
            result.unchanged += page.unchanged
            result.skipped += page.skipped
            result.duplicates += page.duplicates
    except BaseException as exc:
        db.save_sync_state(conn, JOB, started, "failed", _counts(result), f"{type(exc).__name__}: {exc}")
        raise
    db.save_sync_state(conn, JOB, started, "completed", _counts(result))
    log.info("[sync] done: %d tickets with RCA fetched, %d embedded (new/changed text), %d unchanged, %d skipped",
             result.fetched, result.embedded, result.unchanged, len(result.skipped))
    return result


def _counts(r: SyncResult) -> dict[str, int]:
    return {"fetched": r.fetched, "embedded": r.embedded, "unchanged": r.unchanged, "skipped": len(r.skipped)}


# --- scheduler -------------------------------------------------------------------

def next_run_at(now: datetime, hhmm: str) -> datetime:
    """Next occurrence of HH:MM (in now's time zone) strictly after `now`."""
    hh, mm = (int(x) for x in hhmm.split(":"))
    candidate = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    return candidate if candidate > now else candidate + timedelta(days=1)


def is_overdue(conn: psycopg.Connection, now: datetime) -> bool:
    """True when the last successful run is more than a day old (or there never was one)."""
    state = db.get_sync_state(conn, JOB)
    last = state["last_success_started_at"] if state else None
    return last is None or now - last > timedelta(hours=24, minutes=30)


def run_once(settings: Settings, since: date | None = None) -> SyncResult:
    """One complete sync with its own Jira client, DB connection and model (freed afterwards)."""
    from .factory import make_client, make_embedder, open_db, resolve_fields

    client = make_client(settings)
    product_field_id, rca_field_id = resolve_fields(client, settings, require_rca=True)
    conn = open_db(settings)
    embedder = make_embedder(settings)
    try:
        return run_sync(settings, client, conn, embedder, product_field_id, rca_field_id, since=since)  # type: ignore[arg-type]
    finally:
        conn.close()
        del embedder
        gc.collect()      # the scheduler idles all day: give the model's memory back


def run_scheduler(settings: Settings, sleep=time.sleep, max_runs: int | None = None) -> None:
    """Run the nightly sync forever at SYNC_TIME (SYNC_TIMEZONE). Catches up at start if overdue.
    Failed runs are retried (RETRY_DELAYS_MINUTES); errors never stop the scheduler."""
    from .factory import open_db

    tz = ZoneInfo(settings.sync_timezone)
    log.info("[scheduler] nightly sync at %s %s, model %s, RCA field %r", settings.sync_time,
             settings.sync_timezone, settings.model.key, settings.jira_rca_field)
    runs = 0

    def attempt() -> None:
        nonlocal runs
        runs += 1
        for i, delay in enumerate((0, *RETRY_DELAYS_MINUTES)):
            if delay:
                log.warning("[scheduler] retrying in %d min", delay)
                sleep(delay * 60)
            try:
                run_once(settings)
                return
            except Exception:
                log.exception("[scheduler] sync attempt %d failed", i + 1)
        log.error("[scheduler] all attempts failed; the next nightly run will cover the missed window")

    if settings.sync_catch_up_on_start:
        try:
            conn = open_db(settings)
            overdue = is_overdue(conn, datetime.now(timezone.utc))
            conn.close()
        except Exception:
            log.exception("[scheduler] could not read the sync state")
            overdue = False
        if overdue:
            log.info("[scheduler] last successful sync is more than a day old - catching up now")
            attempt()
    while max_runs is None or runs < max_runs:
        nxt = next_run_at(datetime.now(tz), settings.sync_time)
        log.info("[scheduler] next sync at %s", nxt.strftime("%Y-%m-%d %H:%M %Z"))
        while (remaining := (nxt - datetime.now(tz)).total_seconds()) > 0:
            sleep(min(remaining, 300))     # wake up regularly so clock changes / suspends are handled
        attempt()
