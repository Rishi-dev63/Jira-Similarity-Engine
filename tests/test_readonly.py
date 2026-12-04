"""The Jira client must be physically unable to write."""
import re
from pathlib import Path

import pytest

from notbug.jira_client import ReadOnlyJiraClient, ReadOnlySession, ReadOnlyViolation


@pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"])
def test_session_blocks_non_get(method):
    s = ReadOnlySession()
    with pytest.raises(ReadOnlyViolation):
        s.request(method, "https://example.atlassian.net/rest/api/3/issue/CS-1")


def test_session_convenience_methods_blocked():
    s = ReadOnlySession()
    for call in (s.post, s.put, s.patch, s.delete):
        with pytest.raises(ReadOnlyViolation):
            call("https://example.atlassian.net/rest/api/3/issue/CS-1/comment", json={"body": "x"})


@pytest.mark.parametrize(
    "path",
    [
        "/rest/api/3/issue/CS-1",
        "/rest/api/3/issue/CS-1/comment",
        "/rest/api/3/issue/CS-1/transitions",
        "/rest/api/3/search",
    ],
)
def test_client_blocks_non_allowlisted_paths(path):
    client = ReadOnlyJiraClient("https://example.atlassian.net", "a@b.c", "token")
    with pytest.raises(ReadOnlyViolation):
        client._get(path)


def test_no_write_calls_in_source():
    """Static guard: nothing in the package makes an outgoing write HTTP call (POST/PUT/PATCH/DELETE)."""
    pkg = Path(__file__).resolve().parent.parent / "notbug"
    pattern = re.compile(r"\.(post|put|patch|delete)\s*\(|method\s*=\s*['\"](POST|PUT|PATCH|DELETE)", re.I)
    offenders = []
    for f in pkg.glob("*.py"):
        for n, line in enumerate(f.read_text().splitlines(), 1):
            # `@app.post(...)` declares an INCOMING route of this service's own API - not a call to Jira
            if pattern.search(line) and "ReadOnlyViolation" not in line and not line.lstrip().startswith("@app."):
                offenders.append(f"{f.name}:{n}: {line.strip()}")
    assert not offenders, offenders
