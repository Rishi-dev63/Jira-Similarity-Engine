"""Builds the shared pieces (Jira client, database, embedder, Jira field ids) for the CLI, API and scheduler."""
from __future__ import annotations

import logging

from . import db
from .config import Settings
from .embedder import Embedder
from .jira_client import JiraError, ReadOnlyJiraClient, resolve_field_id

log = logging.getLogger(__name__)


def make_client(s: Settings) -> ReadOnlyJiraClient:
    """Create the read-only client and verify the credentials up front. Jira answers
    searches from an unauthenticated caller with an EMPTY result instead of an error, so
    without this check an expired token would look like "0 issues found"."""
    s.require_jira()
    client = ReadOnlyJiraClient(
        s.jira_base_url, s.jira_email, s.jira_api_token,  # type: ignore[arg-type]
        timeout=s.jira_timeout_seconds, max_retries=s.jira_max_retries,
    )
    try:
        client.myself()
    except JiraError as exc:
        raise JiraError(
            f"{exc}\nThe API token is probably expired or revoked. Create a new one at "
            "https://id.atlassian.com/manage-profile/security/api-tokens and update JIRA_API_TOKEN in .env."
        ) from exc
    return client


def make_embedder(s: Settings) -> Embedder:
    return Embedder.from_preset(s.model, device=s.embedding_device, max_seq_length=s.embedding_max_seq_length,
                                batch_size=s.embedding_batch_size, model_path=s.embedding_model_path)


def open_db(s: Settings):
    conn = db.connect(s.database_url)
    db.init_schema(conn)
    return conn


def resolve_fields(client: ReadOnlyJiraClient, s: Settings, require_rca: bool = False) -> tuple[str, str | None]:
    """(product_field_id, rca_field_id). The RCA field is optional for search (results just carry no
    RCA) but required for the nightly sync, which selects tickets by it."""
    product_id, product_name = resolve_field_id(client, s.jira_product_field)
    try:
        rca_id, rca_name = resolve_field_id(client, s.jira_rca_field, "JIRA_RCA_FIELD")
    except JiraError as exc:
        if require_rca:
            raise JiraError(f"RCA field: {exc} (set JIRA_RCA_FIELD to the field name or id)") from exc
        log.warning("RCA field %r not found - results will not include RCA. (%s)", s.jira_rca_field, exc)
        rca_id, rca_name = None, None
    log.info("Jira fields: product = %s (%s), RCA = %s (%s)", product_name, product_id, rca_name, rca_id)
    return product_id, rca_id
