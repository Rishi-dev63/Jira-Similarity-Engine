"""Shared fixtures: a clean `notbug_test` database (separate from the real one) and test settings."""
from dataclasses import replace

import psycopg
import pytest

from notbug import db
from notbug.config import load_settings

from .fakes import ADMIN_URL, FAKE, TEST_URL


@pytest.fixture
def conn():
    try:
        with psycopg.connect(ADMIN_URL, autocommit=True, connect_timeout=3) as admin:
            if not admin.execute("SELECT 1 FROM pg_database WHERE datname = 'notbug_test'").fetchone():
                admin.execute("CREATE DATABASE notbug_test")
    except psycopg.OperationalError:
        pytest.skip("local pgvector database not running (docker compose up -d)")
    c = db.connect(TEST_URL)
    c.execute("DROP TABLE IF EXISTS new_matches, new_issue_embeddings, new_issues, eval_matches, eval_issues, "
              "issue_embeddings, historical_issues, not_a_bug_issues, ingest_state, ingest_skipped, sync_state CASCADE")
    db.init_schema(c)
    yield c
    c.close()


@pytest.fixture
def settings():
    return replace(load_settings(), model=FAKE, similarity_threshold=0.5, threshold_from_env=None,
                   api_key=None, top_k=3, jira_base_url="https://x.atlassian.net", require_rca=False)
