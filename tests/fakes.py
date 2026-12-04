"""Test doubles: a fake read-only Jira and a deterministic bag-of-words embedder (no network, no model)."""
import hashlib
import os

import numpy as np

from notbug.config import ModelPreset
from notbug.jira_client import JiraBadRequest

ADMIN_URL = os.getenv("TEST_ADMIN_DATABASE_URL", "postgresql://notbug:notbug@localhost:5433/notbug")
TEST_URL = os.getenv("TEST_DATABASE_URL", "postgresql://notbug:notbug@localhost:5433/notbug_test")
DIM = 16


class FakeEmbedder:
    """Bag-of-words hashing embedder: similar texts -> similar vectors."""

    def __init__(self):
        self.calls = 0
        self.texts: list[str] = []

    def _vec(self, text):
        v = np.zeros(DIM, dtype=np.float32)
        for w in text.lower().split():
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1
        n = np.linalg.norm(v)
        return v / n if n else v + 1 / np.sqrt(DIM)

    def embed_documents(self, texts):
        self.calls += 1
        self.texts.extend(texts)
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text):
        return self._vec(text)


def issue(key, desc, product="Assessments", summary="Reported issue", rca=None, status="Not a bug"):
    return {"key": key, "fields": {
        "summary": summary,
        "description": None if desc is None else {"type": "doc", "content": [
            {"type": "paragraph", "content": [{"type": "text", "text": desc}]}]},
        "status": {"name": status},
        "created": "2026-03-01T10:00:00.000+0530",
        "updated": "2026-03-02T10:00:00.000+0530",
        "customfield_1": {"value": product},
        "customfield_9": None if rca is None else {"type": "doc", "content": [
            {"type": "paragraph", "content": [{"type": "text", "text": rca}]}]},
    }}


class FakeJira:
    def __init__(self, pages, fail_on_page=None, reject_tokens=False):
        self.pages = pages
        self.fail_on_page = fail_on_page
        self.reject_tokens = reject_tokens
        self.requested_tokens = []
        self.jqls: list[str] = []

    def get_issue(self, key, fields):
        self.jqls.append(f'key = "{key}"')
        for page in self.pages:
            for i in page:
                if i["key"] == key:
                    return i
        return None

    def iter_search_pages(self, jql, fields, start_token=None, max_results=100):
        self.jqls.append(jql)
        if start_token and self.reject_tokens:
            raise JiraBadRequest("token expired")
        idx = int(start_token) if start_token else 0
        while idx < len(self.pages):
            self.requested_tokens.append(idx)
            if self.fail_on_page == idx:
                self.fail_on_page = None
                raise ConnectionError("boom")
            nxt = str(idx + 1) if idx + 1 < len(self.pages) else None
            yield self.pages[idx], nxt
            idx += 1


FAKE = ModelPreset("fake", "Fake model", "fake-model", DIM, threshold=0.5, strong_threshold=0.8)
FAKE2 = ModelPreset("fake2", "Second fake model", "fake-model-2", DIM, threshold=0.6, strong_threshold=0.9)


class OtherEmbedder(FakeEmbedder):
    """A different 'model': same words, reversed vector -> different scores than FakeEmbedder."""

    def _vec(self, text):
        return super()._vec(text)[::-1].copy()


PAGES = [
    [issue("CS-1", "candidate microphone not detected during AI interview"),
     issue("CS-2", "unable to clone the assessment from library", product="Library")],
    [issue("CS-3", "candidate did not receive assessment invitation email"),
     issue("CS-4", None, summary="Timer discrepancy"),          # no description -> summary fallback
     issue("CS-5", None, summary="")],                          # nothing to embed -> skipped
    [issue("CS-6", "403 error learner unable to access the course"),
     issue("CS-3", "candidate did not receive assessment invitation email")],  # duplicate across pages
]
