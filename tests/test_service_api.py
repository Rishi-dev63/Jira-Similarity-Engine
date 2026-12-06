"""Search service (fetch by Jira ID, threshold, top 3, RCA), nightly sync, scheduler clock and HTTP API,
against the `notbug_test` database with a fake Jira and a fake embedder."""
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from notbug import db
from notbug.ingest import run_ingest
from notbug.service import EmptyTicket, SimilarityService, TicketNotFound, single_connection
from notbug.sync import JOB, build_sync_jql, is_overdue, next_run_at, run_sync, sync_window

from .fakes import PAGES, FakeEmbedder, FakeJira, issue

RCA_FIELD = "customfield_9"
NEW = issue("CS-900", "microphone of the candidate is not detected in the AI interview round", status="To Do")
EMPTY = issue("CS-901", None, summary="")


def history_with_rca():
    pages = [list(p) for p in PAGES]
    pages[0][0] = issue("CS-1", "candidate microphone not detected during AI interview",
                        rca="Browser blocked the microphone permission; not a product bug.")
    return pages


@pytest.fixture
def service(conn, settings):
    run_ingest(settings, FakeJira(history_with_rca()), conn, FakeEmbedder(), "customfield_1", rca_field_id=RCA_FIELD)
    jira = FakeJira([[NEW, EMPTY]])
    return SimilarityService(settings, FakeEmbedder(), lambda: single_connection(conn),
                             client_factory=lambda: (jira, "customfield_1", RCA_FIELD))


# --- service ---------------------------------------------------------------------------

def test_search_by_jira_id_fetches_ticket_and_returns_matches_above_threshold(service):
    res = service.search_ticket("cs-900")                       # lower-case key is normalised
    assert res.query["jira_id"] == "CS-900" and res.query["status"] == "To Do" and res.query["source"] == "jira"
    assert res.model == "fake" and res.threshold == 0.5 and res.top_k == 3
    assert res.matches and res.matches[0].jira_id == "CS-1"
    assert all(m.similarity >= 0.5 for m in res.matches) and len(res.matches) <= 3
    assert res.matches[0].rca.startswith("Browser blocked")     # RCA is returned with the match
    assert res.matches[0].url == "https://x.atlassian.net/browse/CS-1"
    assert res.closest is None


def test_threshold_filters_and_closest_is_reported(service):
    res = service.search_ticket("CS-900", threshold=0.9999)
    assert res.matches == [] and res.closest["jira_id"] == "CS-1"
    res = service.search_ticket("CS-900", threshold=0, top_k=2)
    assert len(res.matches) == 2


def test_search_errors(service):
    with pytest.raises(TicketNotFound):
        service.search_ticket("CS-404")
    with pytest.raises(EmptyTicket):
        service.search_ticket("CS-901")
    with pytest.raises(ValueError):
        service.search_ticket('CS-1" OR project = X')           # never reaches Jira


def test_search_text_excludes_its_own_id(service):
    res = service.search_text("Reported issue", "candidate microphone not detected during AI interview",
                              jira_id="CS-1", threshold=0)
    assert "CS-1" not in [m.jira_id for m in res.matches]


def test_rca_is_stored_but_not_embedded(conn, settings):
    emb = FakeEmbedder()
    run_ingest(settings, FakeJira(history_with_rca()), conn, emb, "customfield_1", rca_field_id=RCA_FIELD)
    row = conn.execute("SELECT rca, embedded_text FROM historical_issues WHERE jira_id='CS-1'").fetchone()
    assert row["rca"].startswith("Browser blocked") and "Browser" not in row["embedded_text"]
    assert not any("Browser" in t for t in emb.texts)
    # an ingest without the RCA field keeps the stored RCA
    run_ingest(settings, FakeJira(history_with_rca()), conn, FakeEmbedder(), "customfield_1", restart=True)
    assert conn.execute("SELECT rca FROM historical_issues WHERE jira_id='CS-1'").fetchone()["rca"]


# --- nightly sync ------------------------------------------------------------------------

def test_sync_window_first_run_then_relative(conn, settings):
    now = datetime(2026, 12, 4, 18, 0, tzinfo=timezone.utc)
    cond, _ = sync_window(conn, settings, now)
    assert cond == f'updated >= "{settings.sync_initial_since.isoformat()}"'
    db.save_sync_state(conn, JOB, now - timedelta(hours=24), "completed")
    cond, _ = sync_window(conn, settings, now)
    assert cond == f"updated >= -{24 * 60 + 60}m"                # since last success + 1 h overlap
    db.save_sync_state(conn, JOB, now - timedelta(hours=2), "failed", error="boom")
    assert sync_window(conn, settings, now)[0] == f"updated >= -{24 * 60 + 60}m"   # failures don't move it
    assert sync_window(conn, settings, now, since=date(2026, 11, 1))[0] == 'updated >= "2026-11-01"'
    jql = build_sync_jql(settings, RCA_FIELD, "updated >= -60m")
    assert jql == f'project = "{settings.jira_project_key}" AND updated >= -60m AND cf[9] is not EMPTY ORDER BY updated ASC, key ASC'


def test_run_sync_stores_tickets_with_rca_and_embeds_only_changes(conn, settings):
    t1 = issue("CS-950", "assessment link expired before the candidate started", rca="Link validity set to 1 day")
    t2 = issue("CS-951", "proctoring webcam not detected", rca="Old browser version")
    jira = FakeJira([[t1, t2]])
    emb = FakeEmbedder()
    res = run_sync(settings, jira, conn, emb, "customfield_1", RCA_FIELD)
    assert res.fetched == 2 and res.embedded == 2 and "cf[9] is not EMPTY" in jira.jqls[0]
    rows = {r["jira_id"]: r for r in conn.execute("SELECT jira_id, rca FROM historical_issues")}
    assert rows["CS-950"]["rca"] == "Link validity set to 1 day"
    assert db.model_coverage(conn, "fake")["embedded"] == 2
    state = db.get_sync_state(conn, JOB)
    assert state["last_status"] == "completed" and state["last_counts"]["embedded"] == 2
    # next night: same tickets, RCA edited but text unchanged -> RCA updated, nothing re-embedded
    t1b = issue("CS-950", "assessment link expired before the candidate started", rca="Link validity 1 day (fixed)")
    res2 = run_sync(settings, FakeJira([[t1b, t2]]), conn, FakeEmbedder(), "customfield_1", RCA_FIELD)
    assert res2.embedded == 0 and res2.unchanged == 2
    assert conn.execute("SELECT rca FROM historical_issues WHERE jira_id='CS-950'").fetchone()["rca"].endswith("(fixed)")


def test_failed_sync_is_recorded_and_raises(conn, settings):
    with pytest.raises(ConnectionError):
        run_sync(settings, FakeJira([[issue("CS-1", "x", rca="y")]], fail_on_page=0), conn, FakeEmbedder(),
                 "customfield_1", RCA_FIELD)
    state = db.get_sync_state(conn, JOB)
    assert state["last_status"] == "failed" and "boom" in state["last_error"]
    assert state["last_success_started_at"] is None


# --- scheduler clock -----------------------------------------------------------------------

def test_next_run_at_and_overdue(conn):
    ist = ZoneInfo("Asia/Kolkata")
    assert next_run_at(datetime(2026, 12, 4, 22, 0, tzinfo=ist), "23:30") == datetime(2026, 12, 4, 23, 30, tzinfo=ist)
    assert next_run_at(datetime(2026, 12, 4, 23, 30, tzinfo=ist), "23:30") == datetime(2026, 12, 5, 23, 30, tzinfo=ist)
    now = datetime(2026, 12, 4, 18, 0, tzinfo=timezone.utc)
    assert is_overdue(conn, now)                                   # never ran
    db.save_sync_state(conn, JOB, now - timedelta(hours=20), "completed")
    assert not is_overdue(conn, now)
    db.save_sync_state(conn, JOB, now - timedelta(hours=30), "completed")
    assert is_overdue(conn, now)


# --- HTTP API --------------------------------------------------------------------------------

def _client(service, settings):
    from fastapi.testclient import TestClient

    from notbug.api import create_app
    return TestClient(create_app(settings, service=service))


def test_api_similar_by_id_and_text(service, settings):
    with _client(service, settings) as c:
        r = c.get("/api/v1/similar/CS-900")
        assert r.status_code == 200
        body = r.json()
        assert body["matches"][0]["jira_id"] == "CS-1" and body["matches"][0]["rca"]
        assert body["threshold"] == 0.5 and len(body["matches"]) <= 3
        r = c.get("/api/v1/similar/CS-900", params={"threshold": 0.9999})
        assert r.json()["matches"] == [] and r.json()["closest"]["jira_id"] == "CS-1"
        r = c.post("/api/v1/similar", json={"summary": "Reported issue",
                                            "description": "403 error learner unable to access the course"})
        assert r.status_code == 200 and r.json()["matches"][0]["jira_id"] == "CS-6"
        assert c.get("/health").json()["status"] == "ok"


def test_api_errors(service, settings):
    with _client(service, settings) as c:
        assert c.get("/api/v1/similar/CS-404").status_code == 404
        assert c.get("/api/v1/similar/CS-901").status_code == 422
        assert c.get("/api/v1/similar/not-a-key!").status_code == 400
        assert c.get("/api/v1/similar/CS-900", params={"threshold": 2}).status_code == 422
        assert c.post("/api/v1/similar", json={}).status_code == 422


def test_api_key_required_when_configured(service, settings):
    s = replace(settings, api_key="s3cret")
    service.settings = s
    with _client(service, s) as c:
        assert c.get("/api/v1/similar/CS-900").status_code == 401
        assert c.get("/api/v1/similar/CS-900", headers={"X-API-Key": "wrong"}).status_code == 401
        assert c.get("/api/v1/similar/CS-900", headers={"X-API-Key": "s3cret"}).status_code == 200
        assert c.get("/health").status_code == 200                 # health stays open for probes


# --- only past tickets with RCA ---------------------------------------------------------------

def test_rca_only_returns_only_tickets_with_rca(service):
    # all tickets: CS-1 (has RCA) and others without RCA can match
    every = service.search_ticket("CS-900", threshold=0, rca_only=False)
    assert any(m.rca is None for m in every.matches)
    # RCA only: every returned match has an RCA, top-3 is taken among those
    with_rca = service.search_ticket("CS-900", threshold=0, rca_only=True)
    assert with_rca.rca_only and with_rca.matches and all(m.rca for m in with_rca.matches)
    assert [m.jira_id for m in with_rca.matches] == ["CS-1"]          # only CS-1 has an RCA in this history


def test_rca_only_is_the_default_setting(service, settings):
    service.settings = replace(settings, require_rca=True)
    res = service.search_ticket("CS-900", threshold=0)
    assert res.rca_only and all(m.rca for m in res.matches)
    # blank RCA counts as missing
    with service._connection() as conn:
        conn.execute("UPDATE historical_issues SET rca = '   ' WHERE jira_id = 'CS-1'")
    res = service.search_ticket("CS-900", threshold=0)
    assert res.matches == [] and res.closest is None


def test_api_rca_only_parameter(service, settings):
    with _client(service, settings) as c:
        body = c.get("/api/v1/similar/CS-900", params={"threshold": 0, "rca_only": True}).json()
        assert body["rca_only"] is True and [m["jira_id"] for m in body["matches"]] == ["CS-1"]
        body = c.get("/api/v1/similar/CS-900", params={"threshold": 0, "rca_only": False}).json()
        assert body["rca_only"] is False and len(body["matches"]) == 3
        assert c.get("/health").json()["tickets_with_rca"] == 1


def test_tickets_from_nightly_sync_are_never_stale(conn, settings):
    """A ticket the sync added (newer than the history cutoff) must not be flagged/pruned by `ingest`."""
    run_sync(settings, FakeJira([[issue("CS-960", "report download fails with 500", rca="Cache bug")]]), conn,
             FakeEmbedder(), "customfield_1", RCA_FIELD)
    res = run_ingest(settings, FakeJira(PAGES), conn, FakeEmbedder(), "customfield_1", rca_field_id=RCA_FIELD)
    assert res.completed and "CS-960" not in (res.stale or [])
