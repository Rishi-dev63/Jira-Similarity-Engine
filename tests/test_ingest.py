"""Ingestion + search against a real local pgvector DB (separate `notbug_test` database),
with a fake Jira and a fake deterministic embedder (no network, no model download)."""
from dataclasses import replace

import numpy as np
import pytest

from notbug import db
from notbug.ingest import run_ingest

from .fakes import DIM, FAKE, FAKE2, PAGES, TEST_URL, FakeEmbedder, FakeJira, OtherEmbedder, issue

def count(conn):
    return conn.execute("SELECT count(*) AS n FROM historical_issues").fetchone()["n"]


def test_full_ingest_and_search(conn, settings):
    emb = FakeEmbedder()
    res = run_ingest(settings, FakeJira(PAGES), conn, emb, "customfield_1")
    assert res.completed and res.pages == 3
    assert count(conn) == 5                       # CS-1,2,3,4,6
    assert res.skipped == 1 and res.duplicates == 1
    row = conn.execute("SELECT * FROM historical_issues WHERE jira_id='CS-4'").fetchone()
    assert row["embedded_source"] == "summary" and row["description"] == ""
    assert conn.execute("SELECT product FROM historical_issues WHERE jira_id='CS-2'").fetchone()["product"] == "Library"

    rows = db.similar_issues(conn, "fake", emb.embed_query("microphone not detected in AI interview"), top_k=10)
    assert rows[0]["jira_id"] == "CS-1"
    assert len(rows) == 5
    sims = [r["similarity"] for r in rows]
    assert sims == sorted(sims, reverse=True)

    rows = db.similar_issues(conn, "fake", emb.embed_query("x"), exclude_jira_id="cs-1")
    assert "CS-1" not in [r["jira_id"] for r in rows]
    rows = db.similar_issues(conn, "fake", emb.embed_query("x"), product_contains="libr")
    assert [r["jira_id"] for r in rows] == ["CS-2"]


def test_rerun_does_not_reembed_or_duplicate(conn, settings):
    run_ingest(settings, FakeJira(PAGES), conn, FakeEmbedder(), "customfield_1")
    emb = FakeEmbedder()
    res = run_ingest(settings, FakeJira(PAGES), conn, emb, "customfield_1")
    assert res.completed and res.embedded == 0 and res.unchanged == 5
    assert emb.calls == 0
    assert count(conn) == 5


def test_changed_description_is_reembedded(conn, settings):
    run_ingest(settings, FakeJira(PAGES), conn, FakeEmbedder(), "customfield_1")
    pages = [list(p) for p in PAGES]
    pages[0][0] = issue("CS-1", "completely new text about proctoring webcam", product="Proctoring")
    emb = FakeEmbedder()
    res = run_ingest(settings, FakeJira(pages), conn, emb, "customfield_1")
    assert res.embedded == 1 and emb.texts == ["Reported issue\ncompletely new text about proctoring webcam"]
    row = conn.execute("SELECT description, product FROM historical_issues WHERE jira_id='CS-1'").fetchone()
    assert row["product"] == "Proctoring" and "webcam" in row["description"]


def test_resume_after_failure(conn, settings):
    jira = FakeJira(PAGES, fail_on_page=2)
    with pytest.raises(ConnectionError):
        run_ingest(settings, jira, conn, FakeEmbedder(), "customfield_1")
    state = conn.execute("SELECT * FROM ingest_state").fetchone()
    assert state["status"] == "failed" and state["next_page_token"] == "2" and state["pages_done"] == 2

    jira2 = FakeJira(PAGES)
    emb = FakeEmbedder()
    res = run_ingest(settings, jira2, conn, emb, "customfield_1")
    assert res.resumed and res.completed
    assert jira2.requested_tokens == [2]          # only the missing page fetched
    assert count(conn) == 5
    assert conn.execute("SELECT status, next_page_token FROM ingest_state").fetchone() == \
        {"status": "completed", "next_page_token": None}


def test_expired_token_restarts_without_reembedding(conn, settings):
    with pytest.raises(ConnectionError):
        run_ingest(settings, FakeJira(PAGES, fail_on_page=1), conn, FakeEmbedder(), "customfield_1")
    jira = FakeJira(PAGES, reject_tokens=True)
    emb = FakeEmbedder()
    res = run_ingest(settings, jira, conn, emb, "customfield_1")
    assert res.completed and not res.resumed
    assert jira.requested_tokens == [0, 1, 2]
    assert not any("microphone" in t for t in emb.texts)  # page 0 already stored, not re-embedded
    assert count(conn) == 5


def test_limit_pauses_and_resumes(conn, settings):
    res = run_ingest(settings, FakeJira(PAGES), conn, FakeEmbedder(), "customfield_1", limit=2)
    assert not res.completed and res.pages == 1
    res = run_ingest(settings, FakeJira(PAGES), conn, FakeEmbedder(), "customfield_1")
    assert res.resumed and res.completed and count(conn) == 5


def test_embedded_text_is_summary_plus_cleaned_description(conn, settings):
    pages = [[issue("CS-10", "Timer ran out early.\njohn.doe@gmail.com || acme_corp || x7k2p\nTest Slug: ab12c",
                    summary="Test auto-submitted early | Acme")]]
    run_ingest(settings, FakeJira(pages), conn, FakeEmbedder(), "customfield_1")
    row = conn.execute("SELECT * FROM historical_issues WHERE jira_id='CS-10'").fetchone()
    assert row["embedded_source"] == "summary+description"
    assert row["embedded_text"] == "Test auto-submitted early\nTimer ran out early."
    assert "john.doe@gmail.com" in row["description"]          # original kept for display


def test_reembed_upgrades_old_rows_without_jira(conn, settings):
    run_ingest(settings, FakeJira(PAGES), conn, FakeEmbedder(), "customfield_1")
    # simulate rows created by an older version / older cleaning rules
    conn.execute("UPDATE historical_issues SET content_hash = 'old', embedded_text = NULL")
    conn.execute("UPDATE issue_embeddings SET text_hash = 'old'")
    from notbug.ingest import run_reembed
    emb = FakeEmbedder()
    res = run_reembed(settings, conn, emb, batch_size=2)
    assert res.embedded == 5 and res.unchanged == 0
    assert conn.execute("SELECT count(*) AS n FROM historical_issues WHERE embedded_text IS NULL").fetchone()["n"] == 0
    # second run: nothing to do (resumable / idempotent)
    res2 = run_reembed(settings, conn, FakeEmbedder())
    assert res2.embedded == 0 and res2.unchanged == 5


def test_evaluate_and_workbook(conn, settings, tmp_path):
    from datetime import date

    import openpyxl

    from notbug.evaluate import build_eval_jql, load_report_rows, run_eval
    from notbug.report import write_eval_workbook

    pages = [p[:] for p in PAGES]
    pages[0][1] = issue("CS-2", "unable to clone the assessment from library", product="Library")
    pages[0][1]["fields"]["status"] = {"name": "Permanent Fix Needed"}  # historical real bug
    run_ingest(settings, FakeJira(pages), conn, FakeEmbedder(), "customfield_1")
    new = issue("CS-900", "candidate microphone not detected in AI interview")
    todo = issue("CS-901", "403 error course access broken")
    todo["fields"]["status"] = {"name": "To Do"}
    run = run_eval(settings, FakeJira([[new, todo]]), conn, FakeEmbedder(), "customfield_1",
                   date(2026, 10, 1), top_k=3)
    assert run.by_status == {"Not a bug": 1, "To Do": 1} and run.embedded == 2
    assert count(conn) == 5                                    # new tickets never enter the historical table
    tickets = load_report_rows(conn, run.jira_ids, "fake")
    assert tickets[0]["matches"][0]["match_jira_id"] == "CS-1"  # mic ticket -> mic match
    assert [len(t["matches"]) for t in tickets] == [3, 3]
    statuses = {m["match_jira_id"]: m["status"] for t in tickets for m in t["matches"]}
    assert statuses.get("CS-1") == "Not a bug"

    out = write_eval_workbook(tickets, tmp_path / "eval.xlsx", "https://x.atlassian.net", 3,
                              {"since": "2026-10-01", "threshold": 0.5, "strong_threshold": 0.8})
    wb = openpyxl.load_workbook(out)
    assert wb.sheetnames == ["How to use", "Review", "Match details", "Threshold", "Summary"]
    review = wb["Review"]
    assert review.max_row == 1 + 2                                # one row per ticket
    row = {review.cell(row=1, column=c).value: c for c in range(1, review.max_column + 1)}
    r900 = 2 if review["A2"].value == "CS-900" else 3
    assert review.cell(row=r900, column=row["new_status (now)"]).value == "Not a bug"
    top = review.cell(row=r900, column=row["top_matches (id - similarity - status)"]).value
    assert top.splitlines()[0].startswith("CS-1 - ") and top.splitlines()[0].endswith(" - Not a bug")
    assert review.cell(row=r900, column=row["top1_status"]).value == "Not a bug"
    assert review.cell(row=r900, column=row["above threshold"]).value in ("yes", "strong")
    sim = review.cell(row=r900, column=row["max_similarity"]).value
    assert abs(sim - max(m["similarity"] for m in tickets[0]["matches"])) < 1e-3   # max of top 3
    dv = review.data_validations.dataValidation[0]
    assert dv.formula1.endswith(',None"') and dv.formula1.count(",") == 3
    assert "CHOOSE(" in review.cell(row=2, column=row["picked_match_status"]).value
    assert "DIFFERENT outcome" in review.cell(row=2, column=row["outcome_check"]).value
    assert wb["Match details"].max_row == 1 + 6
    assert out.with_suffix(".csv").exists()

    run2 = run_eval(settings, FakeJira([[new, todo]]), conn, FakeEmbedder(), "customfield_1",
                    date(2026, 10, 1), top_k=3)
    assert run2.embedded == 0 and run2.unchanged == 2           # re-run does not re-embed

    jql = build_eval_jql(settings, date(2026, 10, 1), date(2026, 12, 31), ["Done"])
    assert 'created >= "2026-10-01" AND created < "2027-01-01" AND status IN ("Done")' in jql


def test_legacy_table_is_renamed(settings):
    try:
        c = db.connect(TEST_URL)
    except db.DatabaseError:
        pytest.skip("local pgvector database not running")
    c.execute("DROP TABLE IF EXISTS new_matches, new_issue_embeddings, new_issues, issue_embeddings, "
              "historical_issues, not_a_bug_issues CASCADE")
    c.execute(f"CREATE TABLE not_a_bug_issues (jira_id TEXT PRIMARY KEY, summary TEXT NOT NULL DEFAULT '', "
              f"description TEXT NOT NULL DEFAULT '', product TEXT, status TEXT, created_at TIMESTAMPTZ, "
              f"jira_updated_at TIMESTAMPTZ, embedded_source TEXT NOT NULL, content_hash TEXT NOT NULL, "
              f"embedding_model TEXT NOT NULL, embedding vector({DIM}) NOT NULL, "
              f"first_ingested_at TIMESTAMPTZ NOT NULL DEFAULT now(), last_synced_at TIMESTAMPTZ NOT NULL DEFAULT now())")
    c.execute("INSERT INTO not_a_bug_issues (jira_id, embedded_source, content_hash, embedding_model, embedding) "
              "VALUES ('CS-7', 'summary', 'h', 'm', %s)", ([0.1] * DIM,))
    c.execute("DROP TABLE IF EXISTS issue_embeddings, new_issue_embeddings CASCADE")
    db.init_schema(c)
    assert c.execute("SELECT to_regclass('not_a_bug_issues') AS t").fetchone()["t"] is None
    assert c.execute("SELECT jira_id FROM historical_issues").fetchone()["jira_id"] == "CS-7"
    # the old single embedding moved to the per-model table, keyed by the model it was made with
    assert c.execute("SELECT model, jira_id FROM issue_embeddings").fetchone() == {"model": "m", "jira_id": "CS-7"}
    c.close()


def test_two_models_side_by_side(conn, settings):
    """Ingest with one model, add a second from stored text (no Jira): both stay searchable."""
    run_ingest(settings, FakeJira(PAGES), conn, FakeEmbedder(), "customfield_1")
    from notbug.ingest import run_reembed
    s2 = replace(settings, model=FAKE2)
    jira_calls = FakeJira([])
    res = run_reembed(s2, conn, OtherEmbedder())
    assert res.embedded == 5 and jira_calls.requested_tokens == []
    counts = {r["model"]: r["n"] for r in conn.execute(
        "SELECT model, count(*) AS n FROM issue_embeddings GROUP BY model")}
    assert counts == {"fake": 5, "fake2": 5}
    q = "microphone not detected in AI interview"
    a = db.similar_issues(conn, "fake", FakeEmbedder().embed_query(q), top_k=5)
    b = db.similar_issues(conn, "fake2", OtherEmbedder().embed_query(q), top_k=5)
    assert a[0]["jira_id"] == b[0]["jira_id"] == "CS-1"
    # ingesting again with model 1 does not touch model 2's vectors
    before = conn.execute("SELECT embedded_at FROM issue_embeddings WHERE model='fake2' AND jira_id='CS-1'").fetchone()
    res = run_ingest(settings, FakeJira(PAGES), conn, FakeEmbedder(), "customfield_1")
    assert res.embedded == 0
    after = conn.execute("SELECT embedded_at FROM issue_embeddings WHERE model='fake2' AND jira_id='CS-1'").fetchone()
    assert before == after
    # a changed ticket makes every model's vector for it outdated; each model is refreshed on its own
    pages = [list(p) for p in PAGES]
    pages[0][0] = issue("CS-1", "webcam not detected during proctoring", product="Proctoring")
    run_ingest(settings, FakeJira(pages), conn, FakeEmbedder(), "customfield_1")
    assert db.model_coverage(conn, "fake")["outdated"] == 0
    assert db.model_coverage(conn, "fake2")["outdated"] == 1
    assert run_reembed(s2, conn, OtherEmbedder()).embedded == 1


def test_threshold_filters_matches(conn, settings):
    run_ingest(settings, FakeJira(PAGES), conn, FakeEmbedder(), "customfield_1")
    vec = FakeEmbedder().embed_query("Reported issue candidate microphone not detected during AI interview")
    every = db.similar_issues(conn, "fake", vec, top_k=5)
    assert every[0]["similarity"] > 0.99 and every[1]["similarity"] < 0.9
    strong = db.similar_issues(conn, "fake", vec, top_k=5, min_similarity=0.9)
    assert [r["jira_id"] for r in strong] == ["CS-1"]


def test_settings_model_switch_and_threshold(settings):
    from notbug.config import ConfigError, resolve_model
    assert resolve_model("bge").key == "bge-m3" and resolve_model("BAAI/bge-m3").key == "bge-m3"
    assert resolve_model("Qwen/Qwen3-Embedding-0.6B").key == "qwen3-0.6b"
    s = settings.with_model("arctic")
    assert s.model.key == "arctic-l-v2" and s.similarity_threshold == 0.60 and s.model.query_prompt == "query: "
    assert settings.with_model("bge-m3", 0.8).similarity_threshold == 0.8
    with pytest.raises(ConfigError):
        resolve_model("not-a-model")
    with pytest.raises(ConfigError):
        settings.with_model(None, 1.5)


def test_migrates_single_model_layout():
    """A database from the previous version (one embedding column per table) is migrated in place."""
    try:
        c = db.connect(TEST_URL)
    except db.DatabaseError:
        pytest.skip("local pgvector database not running")
    from notbug.ingest import text_hash
    c.execute("DROP TABLE IF EXISTS new_matches, new_issue_embeddings, new_issues, issue_embeddings, "
              "historical_issues, not_a_bug_issues, ingest_state, ingest_skipped CASCADE")
    c.execute(f"""CREATE TABLE historical_issues (jira_id TEXT PRIMARY KEY, summary TEXT NOT NULL DEFAULT '',
        description TEXT NOT NULL DEFAULT '', product TEXT, status TEXT, created_at TIMESTAMPTZ,
        jira_updated_at TIMESTAMPTZ, embedded_source TEXT NOT NULL, content_hash TEXT NOT NULL,
        embedding_model TEXT NOT NULL, embedding vector({DIM}) NOT NULL, embedded_text TEXT,
        first_ingested_at TIMESTAMPTZ NOT NULL DEFAULT now(), last_synced_at TIMESTAMPTZ NOT NULL DEFAULT now())""")
    c.execute(f"""CREATE TABLE new_issues (jira_id TEXT PRIMARY KEY, summary TEXT NOT NULL DEFAULT '',
        description TEXT NOT NULL DEFAULT '', product TEXT, status TEXT, created_at TIMESTAMPTZ,
        embedded_source TEXT NOT NULL, embedded_text TEXT NOT NULL, content_hash TEXT NOT NULL,
        embedding_model TEXT NOT NULL, embedding vector({DIM}) NOT NULL, fetched_at TIMESTAMPTZ NOT NULL DEFAULT now())""")
    c.execute("""CREATE TABLE new_matches (jira_id TEXT NOT NULL REFERENCES new_issues(jira_id) ON DELETE CASCADE,
        rank INTEGER NOT NULL, match_jira_id TEXT NOT NULL, similarity DOUBLE PRECISION NOT NULL,
        computed_at TIMESTAMPTZ NOT NULL DEFAULT now(), PRIMARY KEY (jira_id, rank))""")
    v = [0.25] * DIM
    c.execute("INSERT INTO historical_issues (jira_id, summary, embedded_source, embedded_text, content_hash, "
              "embedding_model, embedding) VALUES ('CS-1', 'Mic issue', 'summary', 'Mic issue', 'oldhash', "
              "'Qwen/Qwen3-Embedding-0.6B', %s)", (v,))
    c.execute("INSERT INTO new_issues (jira_id, embedded_source, embedded_text, content_hash, embedding_model, "
              "embedding) VALUES ('CS-900', 'summary', 'Mic again', 'q', 'Qwen/Qwen3-Embedding-0.6B', %s)", (v,))
    c.execute("INSERT INTO new_matches (jira_id, rank, match_jira_id, similarity) VALUES ('CS-900', 1, 'CS-1', 0.9)")
    db.init_schema(c)
    e = c.execute("SELECT * FROM issue_embeddings").fetchone()
    assert e["model"] == "qwen3-0.6b" and e["jira_id"] == "CS-1" and e["text_hash"] == text_hash("summary", "Mic issue")
    assert c.execute("SELECT content_hash FROM historical_issues").fetchone()["content_hash"] == e["text_hash"]
    assert c.execute("SELECT model FROM new_issue_embeddings").fetchone()["model"] == "qwen3-0.6b"
    assert c.execute("SELECT model, rank FROM new_matches").fetchone() == {"model": "qwen3-0.6b", "rank": 1}
    assert db.model_coverage(c, "qwen3-0.6b") == {"total": 1, "embedded": 1, "outdated": 0}
    res = db.similar_issues(c, "qwen3-0.6b", np.array(v, dtype=np.float32), top_k=1)
    assert res[0]["jira_id"] == "CS-1" and abs(res[0]["similarity"] - 1) < 1e-6
    db.init_schema(c)        # idempotent
    c.close()
