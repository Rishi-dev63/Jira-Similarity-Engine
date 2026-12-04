from notbug.clean import build_embed_text, clean_summary, clean_text

CS4299 = """A candidate reported that all assessment sections were submitted automatically.

Upon reviewing the event timeline logs, multiple sections were submitted at approximately 5:30 PM.
Kindly refer to the attached screenshots for further details.
halfbloodkrish.01@gmail.com || impetus || 0l5l1

Investigate why multiple sections were automatically submitted at nearly the same timestamp."""


def test_removes_identity_rows_and_boilerplate_keeps_problem():
    t = clean_text(CS4299)
    assert "@" not in t and "impetus" not in t and "0l5l1" not in t
    assert "Kindly refer" not in t
    assert "multiple sections were submitted at approximately 5:30 PM" in t
    assert "Investigate why multiple sections" in t


def test_label_lines_removed():
    t = clean_text(
        "Excel reports are not getting on email.\nEmail id: a.b@x.in\nacc slug: smartshift_logi\n"
        "Test slug: 1ylwq\nCompany slug: epam\ninterview ID: 7284bn6\nCandidate Name: Jatin Singhal\n"
        "Role: CIGNA - Software Engineering Advisor\nInterviewer - Vikas Kumar"
    )
    assert t == "Excel reports are not getting on email."


def test_greeting_signoff_and_name_removed():
    t = clean_text("Hi Team,\nThe cut-off status is wrong.\n\nThanks,\nShashang")
    assert t == "The cut-off status is wrong."


def test_keeps_error_codes_and_short_times():
    t = clean_text("GTD:403 error when opening course at 5:30 PM on 20/02/2026, ref 3f2a9c1e-1111-2222-3333-444455556666")
    assert "GTD:403" in t and "5:30 PM" in t
    assert "20/02/2026" not in t and "3f2a9c1e" not in t


def test_log_blocks_are_truncated():
    log_lines = "\n".join(f'{{"ts": {i}, "evt": "x_{i}", "v": [1,2,3]}}' for i in range(20))
    t = clean_text("Submission failed.\n" + log_lines)
    assert t.count('"evt"') == 3


def test_summary_client_suffix():
    assert clean_summary("Pages not loading in the test | Microgenesis") == "Pages not loading in the test"
    assert clean_summary("Not getting excel reports: Porter") == "Not getting excel reports"
    assert clean_summary("Unexpected error - GST:404") == "Unexpected error - GST:404"
    assert clean_summary("Microphone Not Detected During AI Interview") == "Microphone Not Detected During AI Interview"


def test_build_embed_text_sources():
    assert build_embed_text("Mic not detected", "Candidate denied permission.") == (
        "summary+description", "Mic not detected\nCandidate denied permission.")
    assert build_embed_text("Invite emails", "a@b.com || acme || x1y2z") == ("summary", "Invite emails")
    assert build_embed_text(None, "Editor frozen") == ("description", "Editor frozen")
    assert build_embed_text("", "") == ("", "")
    # summary repeated as the first line of the description is not duplicated
    assert build_embed_text("Editor frozen", "Editor frozen during test") == ("summary+description", "Editor frozen during test")
