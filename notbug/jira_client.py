"""Strictly READ-ONLY Jira Cloud REST client.

Safety guarantees (enforced in code, not just by convention):
  1. The underlying HTTP session refuses every method except GET (and HEAD/OPTIONS are
     refused too) -- POST/PUT/PATCH/DELETE raise ReadOnlyViolation before any network I/O.
  2. Only an explicit allow-list of read endpoints can be called.
  3. Even issue search uses the GET form of /rest/api/3/search/jql, never POST.

Nothing in this module (or this application) creates, edits, comments on, transitions,
resolves or deletes Jira issues.
"""
from __future__ import annotations

import logging
import random
import re
import time
from typing import Any, Iterator

import requests
from requests.auth import HTTPBasicAuth

log = logging.getLogger(__name__)

ALLOWED_METHODS = frozenset({"GET"})
ALLOWED_PATHS = frozenset(
    {
        "/rest/api/3/myself",
        "/rest/api/3/field",
        "/rest/api/3/search/jql",
    }
)
RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})


class JiraError(Exception):
    pass


class ReadOnlyViolation(JiraError):
    """Raised if anything attempts a non-GET request or a non-allow-listed endpoint."""


class JiraAuthError(JiraError):
    pass


class JiraPermissionError(JiraError):
    pass


class JiraBadRequest(JiraError):
    pass


class JiraUnavailable(JiraError):
    pass


class ReadOnlySession(requests.Session):
    """A requests.Session that physically cannot send a write request."""

    def request(self, method, url, *args, **kwargs):  # type: ignore[override]
        if str(method).upper() not in ALLOWED_METHODS:
            raise ReadOnlyViolation(f"Blocked {method} {url}: this client is read-only (GET only).")
        return super().request(method, url, *args, **kwargs)


def _error_detail(resp: requests.Response) -> str:
    try:
        body = resp.json()
    except ValueError:
        return resp.text[:500]
    parts: list[str] = []
    if isinstance(body, dict):
        parts.extend(body.get("errorMessages") or [])
        parts.extend(f"{k}: {v}" for k, v in (body.get("errors") or {}).items())
        if body.get("message"):
            parts.append(str(body["message"]))
    return "; ".join(parts) or resp.text[:500]


class ReadOnlyJiraClient:
    def __init__(
        self,
        base_url: str,
        email: str,
        api_token: str,
        timeout: int = 30,
        max_retries: int = 6,
        session: requests.Session | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.session = session or ReadOnlySession()
        self.session.auth = HTTPBasicAuth(email, api_token)
        self.session.headers.update({"Accept": "application/json", "User-Agent": "notbug-local-reader/1.0"})

    # -- low level ---------------------------------------------------------
    def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        if path not in ALLOWED_PATHS:
            raise ReadOnlyViolation(f"Endpoint {path} is not on the read-only allow-list.")
        url = f"{self.base_url}{path}"
        attempt = 0
        while True:
            attempt += 1
            try:
                resp = self.session.get(url, params=params, timeout=self.timeout)
            except (requests.ConnectionError, requests.Timeout) as exc:
                if attempt > self.max_retries:
                    raise JiraUnavailable(f"Network error calling {path} after {attempt} attempts: {exc}") from exc
                self._sleep(attempt, None, f"network error: {exc}")
                continue

            if resp.status_code == 200:
                try:
                    return resp.json()
                except ValueError as exc:
                    raise JiraError(f"Invalid JSON from {path}: {resp.text[:200]}") from exc

            if resp.status_code in RETRYABLE_STATUS and attempt <= self.max_retries:
                self._sleep(attempt, resp.headers.get("Retry-After"), f"HTTP {resp.status_code}")
                continue

            detail = _error_detail(resp)
            if resp.status_code == 401:
                raise JiraAuthError(f"Jira rejected the credentials (401). Check JIRA_EMAIL / JIRA_API_TOKEN. {detail}")
            if resp.status_code == 403:
                raise JiraPermissionError(f"Access denied (403) for {path}: {detail}")
            if resp.status_code == 400:
                raise JiraBadRequest(f"Bad request (400) for {path}: {detail}")
            if resp.status_code in RETRYABLE_STATUS:
                raise JiraUnavailable(f"Jira still failing with HTTP {resp.status_code} after {attempt} attempts: {detail}")
            raise JiraError(f"Unexpected HTTP {resp.status_code} from {path}: {detail}")

    @staticmethod
    def _sleep(attempt: int, retry_after: str | None, reason: str) -> None:
        delay: float
        try:
            delay = float(retry_after) if retry_after else 0.0
        except ValueError:
            delay = 0.0
        if delay <= 0:
            delay = min(60.0, 2 ** (attempt - 1)) + random.uniform(0, 1)
        log.warning("Jira request retry %d in %.1fs (%s)", attempt, delay, reason)
        time.sleep(delay)

    # -- read-only API -----------------------------------------------------
    def myself(self) -> dict[str, Any]:
        return self._get("/rest/api/3/myself")

    def list_fields(self) -> list[dict[str, Any]]:
        return self._get("/rest/api/3/field")

    def search_page(
        self,
        jql: str,
        fields: list[str],
        next_page_token: str | None = None,
        max_results: int = 100,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "jql": jql,
            "fields": ",".join(fields),
            "maxResults": max_results,
        }
        if next_page_token:
            params["nextPageToken"] = next_page_token
        return self._get("/rest/api/3/search/jql", params)

    def get_issue(self, key: str, fields: list[str]) -> dict[str, Any] | None:
        """One issue by key (e.g. CS-1234), via the same read-only GET search (no extra endpoint).
        Returns None when the issue does not exist or is not visible to this account."""
        key = normalize_issue_key(key)
        try:
            data = self.search_page(f'key = "{key}"', fields, None, 1)
        except JiraBadRequest as exc:
            # Jira answers 400 for a well-formed key that does not exist
            if "does not exist" in str(exc).lower() or "not exist" in str(exc).lower():
                return None
            raise
        issues = data.get("issues") or []
        return issues[0] if issues else None

    def iter_search_pages(
        self,
        jql: str,
        fields: list[str],
        start_token: str | None = None,
        max_results: int = 100,
    ) -> Iterator[tuple[list[dict[str, Any]], str | None]]:
        """Yield (issues, next_page_token) for each page. next_page_token is None on the last page."""
        token = start_token
        while True:
            data = self.search_page(jql, fields, token, max_results)
            issues = data.get("issues") or []
            next_token = data.get("nextPageToken")
            is_last = bool(data.get("isLast")) or not next_token
            yield issues, (None if is_last else next_token)
            if is_last:
                return
            token = next_token


ISSUE_KEY_RE = re.compile(r"^[A-Z][A-Z0-9_]{0,19}-[1-9][0-9]{0,9}$")


def normalize_issue_key(key: str) -> str:
    """Validate a Jira issue key ("cs-1234" -> "CS-1234"). Anything else is rejected, so user input
    can never change the JQL used to fetch it."""
    k = (key or "").strip().upper()
    if not ISSUE_KEY_RE.match(k):
        raise ValueError(f"Not a valid Jira issue key: {key!r} (expected e.g. CS-1234)")
    return k


SYSTEM_FIELD_IDS = frozenset({"components", "labels", "fixVersions", "versions", "issuetype", "priority"})


def resolve_field_id(client: ReadOnlyJiraClient, configured: str, setting: str = "JIRA_PRODUCT_FIELD") -> tuple[str, str]:
    """Turn a field setting (a field id like customfield_10050, or a display name like 'Product')
    into (field_id, field_name). `setting` names the .env variable in error messages."""
    if configured.startswith("customfield_") or configured in SYSTEM_FIELD_IDS:
        for f in client.list_fields():
            if f.get("id") == configured:
                return configured, f.get("name", configured)
        if configured in SYSTEM_FIELD_IDS:
            return configured, configured
        raise JiraError(f"Field id {configured!r} does not exist in this Jira site. Run: python -m notbug fields")

    matches = [f for f in client.list_fields() if (f.get("name") or "").strip().lower() == configured.strip().lower()]
    if len(matches) == 1:
        return matches[0]["id"], matches[0]["name"]
    if not matches:
        raise JiraError(
            f"No Jira field named {configured!r}. Run `python -m notbug fields --search {configured.lower()}` "
            f"and set {setting} to the right field id (e.g. customfield_10050)."
        )
    ids = ", ".join(f"{m['id']} ({m.get('schema', {}).get('custom', m.get('schema', {}).get('type', '?'))})" for m in matches)
    raise JiraError(f"Several fields are named {configured!r}: {ids}. Set {setting} to one of these ids.")
