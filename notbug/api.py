"""HTTP API.

    GET  /health                       liveness + what is loaded
    GET  /api/v1/similar/{jira_id}     fetch the ticket from Jira (read-only), return similar past tickets
    POST /api/v1/similar               same for raw text (summary + description)
    GET  /docs                         interactive OpenAPI docs

Matches are returned only when their similarity is >= the threshold (default: the model's tuned value,
0.73 for BGE-M3), at most TOP_K (default 3). If API_KEY is set, every /api call needs header X-API-Key.
"""
from __future__ import annotations

import logging
import secrets
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Path, Query, Request, Security
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

from . import __version__, db
from .config import Settings, load_settings
from .factory import make_client, make_embedder, resolve_fields
from .jira_client import JiraError, JiraUnavailable
from .service import EmptyTicket, SimilarityService, TicketNotFound

log = logging.getLogger(__name__)


# --- response / request models (also drive the OpenAPI docs at /docs) -------------------

class MatchOut(BaseModel):
    rank: int
    jira_id: str
    similarity: float
    strong: bool = Field(description="similarity >= the model's strong-match threshold")
    status: str | None
    product: str | None
    summary: str
    rca: str | None
    url: str | None


class SearchOut(BaseModel):
    query: dict[str, Any]
    model: str
    threshold: float
    strong_threshold: float
    top_k: int
    rca_only: bool = Field(description="true: only past tickets with RCA filled were searched")
    matches: list[MatchOut] = Field(description="only matches with similarity >= threshold, best first")
    closest: dict[str, Any] | None = Field(None, description="best candidate when no match reached the threshold")
    took_ms: int


class TextIn(BaseModel):
    summary: str | None = Field(None, examples=["Invitation email not received"])
    description: str | None = Field(None, examples=["Candidate says the invitation email never arrived."])
    product: str | None = None
    jira_id: str | None = Field(None, description="excluded from the results if it is already stored")
    threshold: float | None = Field(None, ge=0, le=1)
    top_k: int | None = Field(None, ge=1, le=10)
    rca_only: bool | None = Field(None, description="only past tickets with RCA (default: REQUIRE_RCA, true)")


# --- app ------------------------------------------------------------------------------

def _pool(settings: Settings):
    from pgvector.psycopg import register_vector
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool

    return ConnectionPool(settings.database_url, min_size=1, max_size=4, open=True, timeout=10,
                          kwargs={"row_factory": dict_row, "autocommit": True},
                          configure=register_vector)


def create_app(settings: Settings | None = None, service: SimilarityService | None = None) -> FastAPI:
    settings = settings or load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        pool = None
        if service is None:
            conn = db.connect(settings.database_url)   # create / migrate tables once
            db.init_schema(conn)
            cov = db.model_coverage(conn, settings.model.key)
            conn.close()
            if not cov["embedded"]:
                log.warning("No %s embeddings stored yet - run `notbug ingest` (or reembed) before searching",
                            settings.model.key)
            pool = _pool(settings)
            embedder = make_embedder(settings)
            embedder.embed_query("warm up")              # load the model now, not on the first request

            def jira():
                client = make_client(settings)
                return (client, *resolve_fields(client, settings))

            app.state.service = SimilarityService(settings, embedder, pool.connection, client_factory=jira)
        else:
            app.state.service = service
        log.info("API ready: model %s, threshold %.2f, top_k %d, auth %s", settings.model.key,
                 settings.similarity_threshold, settings.top_k, "on" if settings.api_key else "off")
        yield
        if pool is not None:
            pool.close()

    app = FastAPI(title="NOT-BUG-AGENT", version=__version__, lifespan=lifespan,
                  description="Find similar past CS Jira tickets (local embeddings, read-only Jira).")
    key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

    def require_key(key: str | None = Security(key_header)) -> None:
        if settings.api_key and not (key and secrets.compare_digest(key, settings.api_key)):
            raise HTTPException(status_code=401, detail="missing or wrong X-API-Key")

    def svc(request: Request) -> SimilarityService:
        return request.app.state.service

    @app.exception_handler(TicketNotFound)
    async def _not_found(_, exc):
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(EmptyTicket)
    async def _empty(_, exc):
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(JiraError)
    async def _jira(_, exc):
        status = 503 if isinstance(exc, JiraUnavailable) else 502   # 502: Jira refused (e.g. expired token)
        log.error("Jira error: %s", exc)
        return JSONResponse(status_code=status, content={"detail": f"Jira error: {exc}"})

    @app.exception_handler(db.DatabaseError)
    async def _db(_, exc):
        return JSONResponse(status_code=503, content={"detail": f"database unavailable: {exc}"})

    @app.get("/health", tags=["meta"])
    def health(service: SimilarityService = Depends(svc)) -> dict[str, Any]:
        with service._connection() as conn:
            cov = db.model_coverage(conn, settings.model.key)
            sync = db.get_sync_state(conn, "nightly-rca")
            with_rca = conn.execute(
                f"SELECT count(*) AS n FROM {db.ISSUES_TABLE} WHERE rca IS NOT NULL AND btrim(rca) <> ''"
            ).fetchone()["n"]
        return {"status": "ok", "version": __version__, "model": settings.model.key,
                "threshold": settings.similarity_threshold, "top_k": settings.top_k,
                "rca_only": settings.require_rca, "tickets_with_rca": with_rca,
                "historical_tickets": cov["total"], "embedded": cov["embedded"], "outdated": cov["outdated"],
                "last_nightly_sync": (sync or {}).get("last_success_started_at")}

    @app.get("/api/v1/similar/{jira_id}", response_model=SearchOut, tags=["search"],
             dependencies=[Depends(require_key)])
    def similar_by_id(
        jira_id: str = Path(..., examples=["CS-1234"]),
        threshold: float | None = Query(None, ge=0, le=1, description="default: the model's tuned threshold"),
        top_k: int | None = Query(None, ge=1, le=10),
        rca_only: bool | None = Query(None, description="only past tickets with RCA (default: REQUIRE_RCA, true)"),
        service: SimilarityService = Depends(svc),
    ) -> dict[str, Any]:
        try:
            return service.search_ticket(jira_id, threshold, top_k, rca_only).to_dict()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/similar", response_model=SearchOut, tags=["search"], dependencies=[Depends(require_key)])
    def similar_by_text(body: TextIn, service: SimilarityService = Depends(svc)) -> dict[str, Any]:
        try:
            return service.search_text(body.summary, body.description, body.product, body.jira_id,
                                       body.threshold, body.top_k, body.rca_only).to_dict()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


def serve(settings: Settings) -> None:
    import uvicorn

    uvicorn.run(create_app(settings), host=settings.api_host, port=settings.api_port, log_level="info",
                access_log=True)
