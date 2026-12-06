"""Local PostgreSQL + pgvector storage.

Ticket text/metadata and embeddings are stored separately, so several embedding models can live
side by side and switching models never overwrites another model's vectors:

    historical_issues      one row per historical ticket (text, product, status, content_hash of the text)
    issue_embeddings       (model, jira_id) -> document embedding of that ticket for that model
    new_issues             tickets created after the cutoff (evaluation set), text + metadata
    new_issue_embeddings   (model, jira_id) -> query embedding of a new ticket for that model
    new_matches            (model, jira_id, rank) -> top-k historical matches found with that model
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Iterable

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

log = logging.getLogger(__name__)

ISSUES_TABLE = "historical_issues"
LEGACY_ISSUES_TABLE = "not_a_bug_issues"  # name used before multi-status ingestion


class DatabaseError(Exception):
    pass


@dataclass
class IssueRecord:
    jira_id: str
    summary: str
    description: str
    product: str | None
    status: str | None
    created_at: datetime | None
    jira_updated_at: datetime | None
    embedded_source: str  # summary+description | summary | description | raw
    embedded_text: str
    content_hash: str        # hash of the cleaned text (model-independent)
    rca: str | None = None   # root cause analysis (stored and shown, NOT embedded)
    embedding: np.ndarray | None = None


def connect(database_url: str) -> psycopg.Connection:
    try:
        conn = psycopg.connect(database_url, row_factory=dict_row, connect_timeout=10, autocommit=True)
    except psycopg.OperationalError as exc:
        raise DatabaseError(
            f"Cannot connect to PostgreSQL at {_redact(database_url)}: {exc}\n"
            "Is the database running? (docker compose up -d)"
        ) from exc
    try:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.commit()
    except psycopg.Error as exc:
        conn.close()
        raise DatabaseError(
            "The pgvector extension is not available in this PostgreSQL server. "
            "Use the provided docker-compose.yml (pgvector/pgvector image) or install pgvector."
        ) from exc
    register_vector(conn)
    return conn


def _redact(url: str) -> str:
    if "@" in url and "://" in url:
        scheme, rest = url.split("://", 1)
        creds, host = rest.rsplit("@", 1)
        user = creds.split(":", 1)[0]
        return f"{scheme}://{user}:***@{host}"
    return url


def init_schema(conn: psycopg.Connection, dim: int | None = None) -> None:
    """Create tables (idempotent) and migrate older layouts. `dim` is accepted for backwards
    compatibility; vector columns are untyped so models of any size can coexist."""
    with conn.transaction():
        # one-time rename: keep the rows (and embeddings) ingested under the old table name
        conn.execute(
            f"""
            DO $$ BEGIN
                IF to_regclass('{LEGACY_ISSUES_TABLE}') IS NOT NULL AND to_regclass('{ISSUES_TABLE}') IS NULL THEN
                    ALTER TABLE {LEGACY_ISSUES_TABLE} RENAME TO {ISSUES_TABLE};
                    ALTER INDEX IF EXISTS {LEGACY_ISSUES_TABLE}_pkey RENAME TO {ISSUES_TABLE}_pkey;
                    ALTER INDEX IF EXISTS {LEGACY_ISSUES_TABLE}_product_idx RENAME TO {ISSUES_TABLE}_product_idx;
                END IF;
            END $$
            """
        )
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {ISSUES_TABLE} (
                jira_id          TEXT PRIMARY KEY,
                summary          TEXT NOT NULL DEFAULT '',
                description      TEXT NOT NULL DEFAULT '',
                product          TEXT,
                status           TEXT,
                created_at       TIMESTAMPTZ,
                jira_updated_at  TIMESTAMPTZ,
                embedded_source  TEXT NOT NULL,
                embedded_text    TEXT,
                content_hash     TEXT NOT NULL,
                first_ingested_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                last_synced_at   TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """
        )
        conn.execute(f"ALTER TABLE {ISSUES_TABLE} ADD COLUMN IF NOT EXISTS embedded_text TEXT")
        conn.execute(f"ALTER TABLE {ISSUES_TABLE} ADD COLUMN IF NOT EXISTS rca TEXT")
        # set when the nightly RCA sync stored/refreshed the ticket: such tickets may lie outside the
        # history JQL (newer, other status) and must never be treated as stale by `ingest`
        conn.execute(f"ALTER TABLE {ISSUES_TABLE} ADD COLUMN IF NOT EXISTS rca_synced_at TIMESTAMPTZ")
        conn.execute(f"CREATE INDEX IF NOT EXISTS {ISSUES_TABLE}_product_idx ON {ISSUES_TABLE} (lower(product))")
        conn.execute(f"CREATE INDEX IF NOT EXISTS {ISSUES_TABLE}_status_idx ON {ISSUES_TABLE} (status)")
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS issue_embeddings (
                model        TEXT NOT NULL,
                jira_id      TEXT NOT NULL REFERENCES {ISSUES_TABLE}(jira_id) ON DELETE CASCADE,
                text_hash    TEXT NOT NULL,          -- content_hash of the text this vector was built from
                embedding    vector NOT NULL,
                embedded_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
                PRIMARY KEY (model, jira_id)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ingest_state (
                run_key          TEXT PRIMARY KEY,
                jql              TEXT NOT NULL,
                status           TEXT NOT NULL,          -- running | completed | failed | interrupted
                next_page_token  TEXT,
                pages_done       INTEGER NOT NULL DEFAULT 0,
                issues_seen      INTEGER NOT NULL DEFAULT 0,
                issues_embedded  INTEGER NOT NULL DEFAULT 0,
                issues_unchanged INTEGER NOT NULL DEFAULT 0,
                issues_skipped   INTEGER NOT NULL DEFAULT 0,
                last_error       TEXT,
                started_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
                updated_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
                completed_at     TIMESTAMPTZ
            )
            """
        )
        conn.execute("ALTER TABLE ingest_state ADD COLUMN IF NOT EXISTS model TEXT")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sync_state (
                job                      TEXT PRIMARY KEY,     -- e.g. nightly-rca
                last_run_started_at      TIMESTAMPTZ,
                last_success_started_at  TIMESTAMPTZ,          -- next run fetches tickets updated since then
                last_status              TEXT,                 -- running | completed | failed
                last_error               TEXT,
                last_counts              JSONB,
                updated_at               TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ingest_skipped (
                jira_id   TEXT PRIMARY KEY,
                reason    TEXT NOT NULL,
                seen_at   TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """
        )
    with conn.transaction():
        # "New" tickets (created AFTER the historical cutoff). Kept in their own table so they
        # never become search candidates themselves.
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS new_issues (
                jira_id          TEXT PRIMARY KEY,
                summary          TEXT NOT NULL DEFAULT '',
                description      TEXT NOT NULL DEFAULT '',
                product          TEXT,
                status           TEXT,
                created_at       TIMESTAMPTZ,
                embedded_source  TEXT NOT NULL,
                embedded_text    TEXT NOT NULL,
                content_hash     TEXT NOT NULL,
                fetched_at       TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS new_issue_embeddings (
                model        TEXT NOT NULL,
                jira_id      TEXT NOT NULL REFERENCES new_issues(jira_id) ON DELETE CASCADE,
                text_hash    TEXT NOT NULL,
                embedding    vector NOT NULL,        -- query-side embedding (with the model's query prompt)
                embedded_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
                PRIMARY KEY (model, jira_id)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS new_matches (
                model          TEXT NOT NULL,
                jira_id        TEXT NOT NULL REFERENCES new_issues(jira_id) ON DELETE CASCADE,
                rank           INTEGER NOT NULL,
                match_jira_id  TEXT NOT NULL,
                similarity     DOUBLE PRECISION NOT NULL,
                computed_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
                PRIMARY KEY (model, jira_id, rank)
            )
            """
        )
    _migrate_single_model_layout(conn)


def _has_column(conn: psycopg.Connection, table: str, column: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM information_schema.columns WHERE table_name = %s AND column_name = %s", (table, column)
    ).fetchone() is not None


def _migrate_single_model_layout(conn: psycopg.Connection) -> None:
    """Older versions stored ONE embedding per ticket inside historical_issues / new_issues.
    Move those vectors (no re-embedding) into the per-model tables, then drop the old columns."""
    from .config import resolve_model
    from .ingest import text_hash  # local import: ingest imports db

    def key_for(model_name: str) -> str:
        try:
            return resolve_model(model_name).key
        except Exception:
            return model_name

    for table, emb_table in ((ISSUES_TABLE, "issue_embeddings"), ("new_issues", "new_issue_embeddings")):
        if not _has_column(conn, table, "embedding"):
            continue
        with conn.transaction():
            rows = conn.execute(
                f"SELECT jira_id, embedded_source, embedded_text, embedding_model FROM {table}").fetchall()
            for r in rows:
                # NULL embedded_text = very old rows: leave a hash that never matches -> re-embedded later
                h = text_hash(r["embedded_source"], r["embedded_text"]) if r["embedded_text"] is not None else "legacy"
                conn.execute(f"UPDATE {table} SET content_hash = %s WHERE jira_id = %s", (h, r["jira_id"]))
            for model_name in {r["embedding_model"] for r in rows}:
                conn.execute(
                    f"""INSERT INTO {emb_table} (model, jira_id, text_hash, embedding)
                        SELECT %s, jira_id, content_hash, embedding FROM {table} WHERE embedding_model = %s
                        ON CONFLICT (model, jira_id) DO NOTHING""",
                    (key_for(model_name), model_name),
                )
            conn.execute(f"ALTER TABLE {table} DROP COLUMN embedding, DROP COLUMN IF EXISTS embedding_model")
            log.info("Migrated %d %s embeddings to %s (no re-embedding).", len(rows), table, emb_table)
    if not _has_column(conn, "new_matches", "model"):
        with conn.transaction():
            models = [r["model"] for r in conn.execute("SELECT DISTINCT model FROM new_issue_embeddings")]
            conn.execute("ALTER TABLE new_matches ADD COLUMN model TEXT")
            conn.execute("UPDATE new_matches SET model = %s", (models[0] if len(models) == 1 else "unknown",))
            conn.execute("ALTER TABLE new_matches ALTER COLUMN model SET NOT NULL")
            conn.execute("ALTER TABLE new_matches DROP CONSTRAINT IF EXISTS new_matches_pkey")
            conn.execute("ALTER TABLE new_matches ADD PRIMARY KEY (model, jira_id, rank)")
            log.info("new_matches now keyed by model")


# --- ingest state (resumability) ------------------------------------------------

def get_state(conn: psycopg.Connection, run_key: str) -> dict[str, Any] | None:
    return conn.execute("SELECT * FROM ingest_state WHERE run_key = %s", (run_key,)).fetchone()


def start_state(conn: psycopg.Connection, run_key: str, jql: str, model: str | None = None) -> None:
    conn.execute(
        """
        INSERT INTO ingest_state (run_key, jql, status, model)
        VALUES (%s, %s, 'running', %s)
        ON CONFLICT (run_key) DO UPDATE SET
            jql = EXCLUDED.jql, model = EXCLUDED.model, status = 'running', next_page_token = NULL, pages_done = 0,
            issues_seen = 0, issues_embedded = 0, issues_unchanged = 0, issues_skipped = 0,
            last_error = NULL, started_at = now(), updated_at = now(), completed_at = NULL
        """,
        (run_key, jql, model),
    )


def mark_resumed(conn: psycopg.Connection, run_key: str) -> None:
    conn.execute(
        "UPDATE ingest_state SET status = 'running', last_error = NULL, updated_at = now() WHERE run_key = %s",
        (run_key,),
    )


def checkpoint(
    conn: psycopg.Connection,
    run_key: str,
    next_page_token: str | None,
    seen: int,
    embedded: int,
    unchanged: int,
    skipped: int,
) -> None:
    conn.execute(
        """
        UPDATE ingest_state SET
            next_page_token = %s,
            pages_done = pages_done + 1,
            issues_seen = issues_seen + %s,
            issues_embedded = issues_embedded + %s,
            issues_unchanged = issues_unchanged + %s,
            issues_skipped = issues_skipped + %s,
            updated_at = now()
        WHERE run_key = %s
        """,
        (next_page_token, seen, embedded, unchanged, skipped, run_key),
    )


def finish_state(conn: psycopg.Connection, run_key: str, status: str, error: str | None = None) -> None:
    conn.execute(
        """
        UPDATE ingest_state SET status = %s, last_error = %s, updated_at = now(),
            completed_at = CASE WHEN %s = 'completed' THEN now() ELSE completed_at END,
            next_page_token = CASE WHEN %s = 'completed' THEN NULL ELSE next_page_token END
        WHERE run_key = %s
        """,
        (status, error, status, status, run_key),
    )
    conn.commit()


# --- nightly sync state ------------------------------------------------------------

def get_sync_state(conn: psycopg.Connection, job: str) -> dict[str, Any] | None:
    return conn.execute("SELECT * FROM sync_state WHERE job = %s", (job,)).fetchone()


def save_sync_state(conn: psycopg.Connection, job: str, started_at: datetime, status: str,
                    counts: dict[str, Any] | None = None, error: str | None = None) -> None:
    """status 'completed' also moves last_success_started_at (the next run's window starts there)."""
    import json
    conn.execute(
        """
        INSERT INTO sync_state (job, last_run_started_at, last_status, last_error, last_counts,
                                last_success_started_at)
        VALUES (%s, %s, %s, %s, %s, CASE WHEN %s = 'completed' THEN %s END)
        ON CONFLICT (job) DO UPDATE SET
            last_run_started_at = EXCLUDED.last_run_started_at, last_status = EXCLUDED.last_status,
            last_error = EXCLUDED.last_error, last_counts = EXCLUDED.last_counts, updated_at = now(),
            last_success_started_at = CASE WHEN EXCLUDED.last_status = 'completed'
                                           THEN EXCLUDED.last_run_started_at
                                           ELSE sync_state.last_success_started_at END
        """,
        (job, started_at, status, error, json.dumps(counts or {}), status, started_at),
    )


# --- issues ---------------------------------------------------------------------

def existing_hashes(conn: psycopg.Connection, jira_ids: Iterable[str]) -> dict[str, str]:
    """jira_id -> content_hash (text hash) of stored historical tickets."""
    ids = list(jira_ids)
    if not ids:
        return {}
    rows = conn.execute(
        f"SELECT jira_id, content_hash FROM {ISSUES_TABLE} WHERE jira_id = ANY(%s)", (ids,)
    ).fetchall()
    return {r["jira_id"]: r["content_hash"] for r in rows}


def embedding_hashes(conn: psycopg.Connection, model: str, jira_ids: Iterable[str],
                     table: str = "issue_embeddings") -> dict[str, str]:
    """jira_id -> text_hash of the stored embedding for `model` (missing = not embedded yet)."""
    ids = list(jira_ids)
    if not ids:
        return {}
    rows = conn.execute(
        f"SELECT jira_id, text_hash FROM {table} WHERE model = %s AND jira_id = ANY(%s)", (model, ids)
    ).fetchall()
    return {r["jira_id"]: r["text_hash"] for r in rows}


def upsert_issue(conn: psycopg.Connection, rec: IssueRecord, update_rca: bool = True, from_sync: bool = False) -> None:
    """Insert or update a historical ticket's text and metadata (embeddings are stored separately).
    update_rca=False keeps the stored RCA (used when the RCA field was not fetched).
    from_sync=True marks the ticket as maintained by the nightly RCA sync."""
    conn.execute(
        f"""
        INSERT INTO {ISSUES_TABLE} AS h (jira_id, summary, description, product, status, created_at,
            jira_updated_at, embedded_source, embedded_text, content_hash, rca, rca_synced_at)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, CASE WHEN %s THEN now() END)
        ON CONFLICT (jira_id) DO UPDATE SET
            summary = EXCLUDED.summary, description = EXCLUDED.description,
            product = EXCLUDED.product, status = EXCLUDED.status, created_at = EXCLUDED.created_at,
            jira_updated_at = EXCLUDED.jira_updated_at, embedded_source = EXCLUDED.embedded_source,
            embedded_text = EXCLUDED.embedded_text, content_hash = EXCLUDED.content_hash,
            rca = CASE WHEN %s THEN EXCLUDED.rca ELSE h.rca END,
            rca_synced_at = COALESCE(EXCLUDED.rca_synced_at, h.rca_synced_at), last_synced_at = now()
        """,
        (rec.jira_id, rec.summary, rec.description, rec.product, rec.status, rec.created_at,
         rec.jira_updated_at, rec.embedded_source, rec.embedded_text, rec.content_hash, rec.rca, from_sync,
         update_rca),
    )
    conn.execute("DELETE FROM ingest_skipped WHERE jira_id = %s", (rec.jira_id,))


def save_embedding(conn: psycopg.Connection, model: str, jira_id: str, text_hash: str, embedding: np.ndarray,
                   table: str = "issue_embeddings") -> None:
    conn.execute(
        f"""
        INSERT INTO {table} (model, jira_id, text_hash, embedding) VALUES (%s, %s, %s, %s)
        ON CONFLICT (model, jira_id) DO UPDATE SET
            text_hash = EXCLUDED.text_hash, embedding = EXCLUDED.embedding, embedded_at = now()
        """,
        (model, jira_id, text_hash, embedding),
    )


def record_skip(conn: psycopg.Connection, jira_id: str, reason: str) -> None:
    conn.execute(
        """
        INSERT INTO ingest_skipped (jira_id, reason) VALUES (%s, %s)
        ON CONFLICT (jira_id) DO UPDATE SET reason = EXCLUDED.reason, seen_at = now()
        """,
        (jira_id, reason),
    )


def all_issue_texts(conn: psycopg.Connection) -> list[dict[str, Any]]:
    return conn.execute(
        f"SELECT jira_id, summary, description, embedded_source, embedded_text, content_hash "
        f"FROM {ISSUES_TABLE} ORDER BY jira_id"
    ).fetchall()


def update_text(conn: psycopg.Connection, jira_id: str, source: str, text: str, content_hash: str) -> None:
    """Cleaning rules changed: store the new cleaned text and its hash."""
    conn.execute(
        f"UPDATE {ISSUES_TABLE} SET embedded_source = %s, embedded_text = %s, content_hash = %s WHERE jira_id = %s",
        (source, text, content_hash, jira_id),
    )


# --- new tickets (evaluation set) ----------------------------------------------------

def upsert_new_issue(conn: psycopg.Connection, rec: IssueRecord) -> None:
    conn.execute(
        """
        INSERT INTO new_issues (jira_id, summary, description, product, status, created_at,
            embedded_source, embedded_text, content_hash)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (jira_id) DO UPDATE SET
            summary = EXCLUDED.summary, description = EXCLUDED.description,
            product = EXCLUDED.product, status = EXCLUDED.status, created_at = EXCLUDED.created_at,
            embedded_source = EXCLUDED.embedded_source, embedded_text = EXCLUDED.embedded_text,
            content_hash = EXCLUDED.content_hash, fetched_at = now()
        """,
        (rec.jira_id, rec.summary, rec.description, rec.product, rec.status, rec.created_at,
         rec.embedded_source, rec.embedded_text, rec.content_hash),
    )


def new_issues(conn: psycopg.Connection, jira_ids: list[str], model: str | None = None) -> list[dict[str, Any]]:
    """New tickets; with `model`, each row also carries that model's query `embedding`."""
    if model is None:
        return conn.execute(
            "SELECT * FROM new_issues WHERE jira_id = ANY(%s) ORDER BY created_at, jira_id", (jira_ids,)
        ).fetchall()
    return conn.execute(
        """SELECT n.*, e.embedding FROM new_issues n
           JOIN new_issue_embeddings e ON e.jira_id = n.jira_id AND e.model = %s
           WHERE n.jira_id = ANY(%s) ORDER BY n.created_at, n.jira_id""",
        (model, jira_ids),
    ).fetchall()


def save_new_matches(conn: psycopg.Connection, model: str, jira_id: str, rows: list[dict[str, Any]]) -> None:
    conn.execute("DELETE FROM new_matches WHERE model = %s AND jira_id = %s", (model, jira_id))
    for rank, r in enumerate(rows, 1):
        conn.execute(
            "INSERT INTO new_matches (model, jira_id, rank, match_jira_id, similarity) VALUES (%s, %s, %s, %s, %s)",
            (model, jira_id, rank, r["jira_id"], float(r["similarity"])),
        )


def stale_rows(conn: psycopg.Connection, since) -> list[str]:
    """Rows loaded by `ingest` that a full run started at `since` no longer returned (e.g. the ticket was
    re-opened or moved out of the configured statuses). Tickets maintained by the nightly RCA sync are
    excluded: they can legitimately lie outside the history JQL."""
    return [r["jira_id"] for r in conn.execute(
        f"SELECT jira_id FROM {ISSUES_TABLE} WHERE last_synced_at < %s AND rca_synced_at IS NULL ORDER BY jira_id",
        (since,))]


# --- search ---------------------------------------------------------------------

def model_coverage(conn: psycopg.Connection, model: str) -> dict[str, int]:
    """How many historical tickets have an (up-to-date) embedding for `model`."""
    return conn.execute(
        f"""SELECT (SELECT count(*) FROM {ISSUES_TABLE}) AS total,
                   count(e.jira_id) AS embedded,
                   count(e.jira_id) FILTER (WHERE e.text_hash <> h.content_hash) AS outdated
            FROM issue_embeddings e JOIN {ISSUES_TABLE} h ON h.jira_id = e.jira_id
            WHERE e.model = %s""",
        (model,),
    ).fetchone()


def similar_issues(
    conn: psycopg.Connection,
    model: str,
    query_embedding: np.ndarray,
    top_k: int = 10,
    exclude_jira_id: str | None = None,
    product_contains: str | None = None,
    min_similarity: float | None = None,
    with_rca: bool = False,
) -> list[dict[str, Any]]:
    """Exact cosine-similarity search over `model`'s embeddings (no approximate index -> no missed
    neighbours). With `min_similarity`, only matches at or above it are returned; with `with_rca`,
    only historical tickets whose RCA is filled."""
    where = ["e.model = %s"]
    params: list[Any] = [query_embedding, model]
    if exclude_jira_id:
        where.append("upper(h.jira_id) <> upper(%s)")
        params.append(exclude_jira_id)
    if product_contains:
        escaped = product_contains.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        where.append("h.product ILIKE %s")
        params.append(f"%{escaped}%")
    if with_rca:
        where.append("h.rca IS NOT NULL AND btrim(h.rca) <> ''")
    if min_similarity is not None:
        where.append("1 - (e.embedding <=> %s) >= %s")
        params.extend([query_embedding, min_similarity])
    params.extend([query_embedding, top_k])
    sql = f"""
        SELECT h.jira_id, h.summary, h.description, h.product, h.status, h.rca, h.embedded_source,
               h.embedded_text, h.created_at, 1 - (e.embedding <=> %s) AS similarity
        FROM {ISSUES_TABLE} h JOIN issue_embeddings e ON e.jira_id = h.jira_id
        WHERE {' AND '.join(where)}
        ORDER BY e.embedding <=> %s
        LIMIT %s
    """
    return conn.execute(sql, params).fetchall()


def stats(conn: psycopg.Connection) -> dict[str, Any]:
    issues = conn.execute(
        f"""SELECT count(*) AS total,
                   count(*) FILTER (WHERE embedded_source = 'summary') AS summary_only,
                   count(*) FILTER (WHERE embedded_source = 'summary+description') AS summary_and_description,
                   count(*) FILTER (WHERE embedded_text IS NULL) AS old_format,
                   count(DISTINCT product) AS products,
                   min(created_at) AS oldest, max(created_at) AS newest,
                   max(last_synced_at) AS last_synced
            FROM {ISSUES_TABLE}"""
    ).fetchone()
    by_product = conn.execute(
        f"SELECT coalesce(product, '(none)') AS product, count(*) AS n FROM {ISSUES_TABLE} "
        "GROUP BY 1 ORDER BY n DESC, 1 LIMIT 20"
    ).fetchall()
    by_status = conn.execute(
        f"SELECT coalesce(status, '(none)') AS status, count(*) AS n FROM {ISSUES_TABLE} GROUP BY 1 ORDER BY n DESC"
    ).fetchall()
    skipped = conn.execute("SELECT count(*) AS n FROM ingest_skipped").fetchone()["n"]
    models = conn.execute(
        f"""SELECT e.model, count(*) AS embedded,
                   count(*) FILTER (WHERE e.text_hash <> h.content_hash) AS outdated
            FROM issue_embeddings e JOIN {ISSUES_TABLE} h ON h.jira_id = e.jira_id
            GROUP BY e.model ORDER BY e.model"""
    ).fetchall()
    runs = conn.execute("SELECT * FROM ingest_state ORDER BY updated_at DESC").fetchall()
    return {"issues": issues, "by_product": by_product, "by_status": by_status, "skipped": skipped, "runs": runs,
            "models": models}
