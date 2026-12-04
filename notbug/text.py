"""Turning Jira field values into plain text."""
from __future__ import annotations

import re
from typing import Any

_BLOCK_NODES = {
    "paragraph", "heading", "blockquote", "codeBlock", "listItem", "tableRow",
    "panel", "rule", "mediaSingle", "mediaGroup", "expand", "nestedExpand",
    "decisionItem", "taskItem", "bulletList", "orderedList", "table",
}


def adf_to_text(node: Any) -> str:
    """Convert an Atlassian Document Format (ADF) value (Jira API v3 description) to plain text.
    Plain strings (API v2 / wiki markup) are returned unchanged."""
    if node is None:
        return ""
    if isinstance(node, str):
        return normalize_whitespace(node)
    parts: list[str] = []
    _walk(node, parts)
    return normalize_whitespace("".join(parts))


def _walk(node: Any, out: list[str]) -> None:
    if isinstance(node, list):
        for child in node:
            _walk(child, out)
        return
    if not isinstance(node, dict):
        return

    ntype = node.get("type")
    attrs = node.get("attrs") or {}

    if ntype == "text":
        out.append(node.get("text", ""))
        return
    if ntype == "hardBreak":
        out.append("\n")
        return
    if ntype == "mention":
        out.append(attrs.get("text") or "@user")
        return
    if ntype == "emoji":
        out.append(attrs.get("text") or attrs.get("shortName") or "")
        return
    if ntype in {"inlineCard", "blockCard", "embedCard"}:
        out.append(attrs.get("url") or "")
        return
    if ntype == "date":
        out.append(str(attrs.get("timestamp", "")))
        return
    if ntype == "status":
        out.append(attrs.get("text") or "")
        return
    if ntype in {"media", "mediaInline"}:
        return  # attachments carry no useful text

    if ntype == "listItem":
        out.append("- ")
    if ntype in {"tableCell", "tableHeader"}:
        _walk(node.get("content") or [], out)
        out.append(" | ")
        return

    _walk(node.get("content") or [], out)

    if ntype in _BLOCK_NODES:
        out.append("\n")


def normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace(" ", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def field_value_to_text(value: Any) -> str | None:
    """Flatten a Jira field value (select option, multi-select, component list,
    cascading select, user, plain string, number) into display text."""
    if value is None:
        return None
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, (int, float, bool)):
        return str(value)
    if isinstance(value, list):
        items = [field_value_to_text(v) for v in value]
        joined = ", ".join(i for i in items if i)
        return joined or None
    if isinstance(value, dict):
        if value.get("type") == "doc":  # rich-text custom field
            return adf_to_text(value) or None
        base = value.get("value") or value.get("name") or value.get("displayName") or value.get("key")
        child = value.get("child")
        if base and isinstance(child, dict):
            child_text = field_value_to_text(child)
            return f"{base} > {child_text}" if child_text else str(base)
        return str(base).strip() if base else None
    return str(value)


def one_line(text: str, width: int) -> str:
    flat = re.sub(r"\s+", " ", text or "").strip()
    return flat if len(flat) <= width else flat[: width - 1] + "…"
