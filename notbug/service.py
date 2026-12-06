"""Similarity search as a reusable service (used by the HTTP API and the CLI).

    search_ticket("CS-1234")  -> fetch the ticket from Jira (read-only) -> clean -> embed -> top matches
    search_text(summary, description)  -> same, for text that is not (yet) in Jira

Only matches whose similarity is >= the threshold are returned (at most top_k). When none qualify,
`closest` names the best candidate so the caller can see how far off it was.
"""
from __future__ import annotations

import logging
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Iterator

from . import db
from .clean import build_embed_text
from .config import Settings
from .embedder import Embedder
from .ingest import fields_to_fetch, parse_issue
from .jira_client import ReadOnlyJiraClient, normalize_issue_key

log = logging.getLogger(__name__)


class TicketNotFound(Exception):
    pass


class EmptyTicket(Exception):
    pass


@dataclass
class Match:
    rank: int
    jira_id: str
    similarity: float
    strong: bool
    status: str | None
    product: str | None
    summary: str
    rca: str | None
    url: str | None


@dataclass
class SearchResult:
    query: dict[str, Any]
    model: str
    threshold: float
    strong_threshold: float
    top_k: int
    rca_only: bool                             # True: only past tickets with RCA filled were searched
    matches: list[Match] = field(default_factory=list)
    closest: dict[str, Any] | None = None     # best candidate when nothing reached the threshold
    took_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SimilarityService:
    def __init__(
        self,
        settings: Settings,
        embedder: Embedder,
        connection: Callable[[], Any],
        client_factory: Callable[[], tuple[ReadOnlyJiraClient, str, str | None]] | None = None,
    ) -> None:
        """`connection()` is a context manager yielding a DB connection (a pool in the API, one
        connection in the CLI). `client_factory()` returns (jira_client, product_field_id, rca_field_id);
        it is called lazily and cached, so the service starts even if Jira is unreachable."""
        self.settings = settings
        self.embedder = embedder
        self._connection = connection
        self._client_factory = client_factory
        self._jira: tuple[ReadOnlyJiraClient, str, str | None] | None = None
        self._jira_lock = threading.Lock()
        self._embed_lock = threading.Lock()   # one encode at a time; the model is not shared across threads

    # --- Jira -------------------------------------------------------------------
    def jira(self) -> tuple[ReadOnlyJiraClient, str, str | None]:
        with self._jira_lock:
            if self._jira is None:
                if self._client_factory is None:
                    raise RuntimeError("Jira is not configured for this service")
                self._jira = self._client_factory()
            return self._jira

    def fetch_ticket(self, jira_id: str) -> db.IssueRecord:
        key = normalize_issue_key(jira_id)
        client, product_field_id, rca_field_id = self.jira()
        issue = client.get_issue(key, fields_to_fetch(product_field_id, rca_field_id))
        if issue is None:
            raise TicketNotFound(f"{key} does not exist in Jira or is not visible to this account")
        parsed = parse_issue(issue, product_field_id, self.settings, rca_field_id)
        if parsed.record is None:
            raise EmptyTicket(f"{key} has no summary or description to compare")
        return parsed.record

    # --- search -----------------------------------------------------------------
    def search_ticket(self, jira_id: str, threshold: float | None = None, top_k: int | None = None,
                      rca_only: bool | None = None) -> SearchResult:
        t0 = time.perf_counter()
        rec = self.fetch_ticket(jira_id)
        query = {"jira_id": rec.jira_id, "summary": rec.summary, "status": rec.status, "product": rec.product,
                 "created_at": rec.created_at.isoformat() if rec.created_at else None, "source": "jira"}
        return self._search(rec.embedded_text, query, rec.jira_id, threshold, top_k, t0, rca_only)

    def search_text(self, summary: str | None, description: str | None, product: str | None = None,
                    jira_id: str | None = None, threshold: float | None = None,
                    top_k: int | None = None, rca_only: bool | None = None) -> SearchResult:
        t0 = time.perf_counter()
        _, text = build_embed_text(summary, description)
        if not text:
            raise EmptyTicket("summary and description are empty")
        key = normalize_issue_key(jira_id) if jira_id else None
        query = {"jira_id": key, "summary": summary, "status": None, "product": product, "created_at": None,
                 "source": "text"}
        return self._search(text, query, key, threshold, top_k, t0, rca_only)

    def _search(self, text: str, query: dict[str, Any], exclude: str | None, threshold: float | None,
                top_k: int | None, t0: float, rca_only: bool | None = None) -> SearchResult:
        s = self.settings
        thr = s.similarity_threshold if threshold is None else threshold
        k = s.top_k if top_k is None else top_k
        rca = s.require_rca if rca_only is None else rca_only
        with self._embed_lock:
            vec = self.embedder.embed_query(text)
        with self._connection() as conn:
            rows = db.similar_issues(conn, s.model.key, vec, top_k=k, exclude_jira_id=exclude, with_rca=rca)
        base = f"{s.jira_base_url}/browse/" if s.jira_base_url else None
        matches = [
            Match(rank=i, jira_id=r["jira_id"], similarity=round(float(r["similarity"]), 4),
                  strong=float(r["similarity"]) >= s.model.strong_threshold, status=r["status"],
                  product=r["product"], summary=r["summary"], rca=r.get("rca"),
                  url=f"{base}{r['jira_id']}" if base else None)
            for i, r in enumerate((r for r in rows if r["similarity"] >= thr), 1)
        ]
        closest = None
        if not matches and rows:
            closest = {"jira_id": rows[0]["jira_id"], "similarity": round(float(rows[0]["similarity"]), 4)}
        return SearchResult(query=query, model=s.model.key, threshold=thr, strong_threshold=s.model.strong_threshold,
                            top_k=k, rca_only=rca, matches=matches, closest=closest,
                            took_ms=int((time.perf_counter() - t0) * 1000))


@contextmanager
def single_connection(conn) -> Iterator[Any]:
    """Adapter so a plain connection can be used where the service expects a context manager."""
    yield conn
