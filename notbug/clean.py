"""Build the text that gets embedded: summary + description with identity/noise removed.

The full original description is still stored and displayed; only the embedded text is
cleaned. The exact same function is applied to the new issue entered in `search`, so both
sides of the comparison are treated identically.

Bump CLEANING_VERSION whenever the rules change: the content hash includes it, so the
next `reembed` / `ingest` automatically re-embeds every affected issue.
"""
from __future__ import annotations

import re

CLEANING_VERSION = "2"

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_URL = re.compile(r"(?:https?://|www\.)\S+", re.I)
_UUID = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)
# long random-looking tokens that mix letters and digits (hashes, tokens, request ids)
_LONG_ID = re.compile(r"\b(?=[\w-]*\d)(?=[\w-]*[a-z])[\w-]{16,}\b", re.I)
_ISO_TS = re.compile(
    r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?\b"
)
_DMY = re.compile(r"\b\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}\b")
_PHONE = re.compile(r"(?<![\w.])\+?\d[\d -]{8,}\d(?![\w.])")

_SEP = r"\s*[:=\-–—#]\s*"
_SLUG_LABEL = r"(?:(?:account|acc|company|customer|client|org|organi[sz]ation|test|problem|assessment|contest|course)\s*)?slug"
_EMAIL_LABEL = r"(?:(?:candidate|user|interviewer|recruiter|client|customer)\s*)?(?:e-?mail|mail)(?:\s*id)?"
_ID_LABEL = r"(?:interview|test|contest|attempt|candidate|user|invite|invitation|session|report|submission|problem|question|account|company|org|order|request)\s*id"
_NAME_LABEL = r"(?:candidate|customer|client|company|interviewer|recruiter|user|account|org|organi[sz]ation)\s*name"

# "Label: value" -> whole line is identity data
_LABEL_LINE = re.compile(
    rf"^\s*[-*•]?\s*(?:{_SLUG_LABEL}|{_EMAIL_LABEL}|{_ID_LABEL}|{_NAME_LABEL}|interviewer|candidate|account|company|client|customer|role|job role|position|schedule(?:d)?(?: date)?(?: and time)?|date and time|time slot){_SEP}.*$",
    re.I,
)
# the same labels appearing mid-sentence: remove label + one token value
_LABEL_INLINE = re.compile(rf"\b(?:{_SLUG_LABEL}|{_EMAIL_LABEL}|{_ID_LABEL}){_SEP}\S+", re.I)

_GREETING = re.compile(r"^\s*(?:hi|hello|hey|dear)\b[^.!?\n]{0,30}[,!.]?\s*$", re.I)
_SIGNOFF = re.compile(
    r"^\s*(?:thanks|thank you|thanks\s*(?:&|and)\s*regards|regards|best regards|warm regards|"
    r"kind regards|best|cheers|looking forward to (?:your|a) (?:response|reply)|"
    r"thanks in advance)[\s,.!]*$",
    re.I,
)
_BOILERPLATE = [
    re.compile(p, re.I)
    for p in (
        r"(?:kindly|please)\s+(?:refer|find|check|see|look)\s+(?:to\s+|at\s+)?(?:the\s+)?(?:attached|attachment|below|above|screenshots?|ss)[^.\n]*\.?",
        r"\bPFA\b[^.\n]*\.?",
        r"\b(?:screenshots?|recordings?|videos?|attachments?)\s+(?:is|are)\s+attached[^.\n]*\.?",
        r"\battached\s+(?:is|are)?\s*(?:the\s+)?(?:screenshots?|recordings?|videos?|files?)[^.\n]*\.?",
        r"(?:^|(?<=[.!?]\s))please check\.?(?=\s|$)",
        r"^\s*(?:for\s+)?your reference\.?\s*$",
    )
]

_COMPANY_LINE = re.compile(
    r"^[\w&.,' -]{2,60}\b(?:ltd|limited|pvt|private|inc|llp|llc|corp|corporation|technologies|solutions)\.?$", re.I
)
# "Problem description | ClientName" or "Problem description: ClientName" (summary only)
_SUMMARY_CLIENT_SUFFIX = re.compile(r"^(?P<body>(?:\S+\s+){2,}\S+?)\s*(?:\||:)\s*(?P<client>[A-Z][\w&.]*(?:\s+[A-Z][\w&.]*){0,2})\s*$")

# a label whose value was removed, e.g. "Email id", "API:", "Candidate's test access Url:"
_DANGLING_LABEL = re.compile(r"^[\w’' -]{0,40}?\b(?:e-?mail(?:\s*ids?)?|urls?|links?|api|slugs?|access code)\s*[:\-]?$", re.I)

_MAX_LINE_CHARS = 400
_MAX_CODE_LINES_IN_A_ROW = 3


def _is_codeish(line: str) -> bool:
    """Log lines, JSON, stack traces: mostly symbols/digits rather than words."""
    stripped = line.strip()
    if len(stripped) < 25:
        return False
    wordish = sum(ch.isalpha() or ch == " " for ch in stripped)
    return wordish / len(stripped) < 0.6


def _is_identity_row(line: str) -> bool:
    """Rows like 'email || account_slug || test_slug' -- only short tokens between separators."""
    if not re.search(r"\|\||\s\|\s|;", line):
        return False
    segments = [s.strip() for s in re.split(r"\|\||\||;", line) if s.strip()]
    return bool(segments) and all(len(s.split()) <= 3 for s in segments)


def _looks_like_name(line: str) -> bool:
    words = line.strip().strip(",.").split()
    return 0 < len(words) <= 3 and all(w[:1].isupper() or not w[:1].isalpha() for w in words)


def clean_text(text: str | None) -> str:
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    out: list[str] = []
    code_run = 0
    after_signoff = False
    for raw in text.split("\n"):
        line = raw.strip()
        if not line:
            after_signoff = False
            code_run = 0
            out.append("")
            continue

        if _LABEL_LINE.match(line) or _COMPANY_LINE.match(line):
            continue
        # identity rows are recognised before emails are stripped, while they still have structure
        if _EMAIL.search(line) and _is_identity_row(line):
            continue
        if _GREETING.match(line):
            continue
        if _SIGNOFF.match(line):
            after_signoff = True
            continue
        if after_signoff and _looks_like_name(line):
            continue
        after_signoff = False

        line = _EMAIL.sub(" ", line)
        line = _URL.sub(" ", line)
        line = _UUID.sub(" ", line)
        line = _LABEL_INLINE.sub(" ", line)
        line = _ISO_TS.sub(" ", line)
        line = _DMY.sub(" ", line)
        line = _PHONE.sub(" ", line)
        line = _LONG_ID.sub(" ", line)
        for pat in _BOILERPLATE:
            line = pat.sub(" ", line)

        line = re.sub(r"\s*(\|\|)\s*(\|\|\s*)*", " ", line)
        line = re.sub(r"[ \t]{2,}", " ", line).strip(" ,;|-–")
        if not re.search(r"[A-Za-z]{2,}", line) or _DANGLING_LABEL.match(line) or len(line) <= 3:
            continue  # only punctuation / numbers / an empty label left

        if _is_codeish(line):
            code_run += 1
            if code_run > _MAX_CODE_LINES_IN_A_ROW:
                continue
        else:
            code_run = 0
        if len(line) > _MAX_LINE_CHARS:
            line = line[:_MAX_LINE_CHARS].rsplit(" ", 1)[0] + " …"
        out.append(line)

    cleaned = "\n".join(out)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def clean_summary(summary: str | None) -> str:
    s = clean_text(summary)
    m = _SUMMARY_CLIENT_SUFFIX.match(s)
    if m and not re.search(r"\d", m.group("client")):
        s = m.group("body").rstrip(" |:")
    return s


def build_embed_text(summary: str | None, description: str | None) -> tuple[str, str]:
    """Return (embedded_source, text). embedded_source is one of
    'summary+description', 'summary', 'description', 'raw' (cleaning removed everything)
    or '' (nothing at all)."""
    s = clean_summary(summary)
    d = clean_text(description)
    if s and d:
        # many descriptions repeat the summary as their first line - don't say it twice
        if d.lower().startswith(s.lower()):
            return "summary+description", d
        return "summary+description", f"{s}\n{d}"
    if s:
        return "summary", s
    if d:
        return "description", d
    raw = "\n".join(p.strip() for p in (summary or "", description or "") if p and p.strip())
    return ("raw", raw) if raw else ("", "")
