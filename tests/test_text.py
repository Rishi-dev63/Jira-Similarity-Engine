from notbug.text import adf_to_text, field_value_to_text


def test_adf_to_text_paragraphs_lists_mentions():
    adf = {
        "type": "doc",
        "version": 1,
        "content": [
            {"type": "paragraph", "content": [
                {"type": "text", "text": "Candidate "},
                {"type": "mention", "attrs": {"text": "@Ritesh"}},
                {"type": "text", "text": " cannot start test."},
            ]},
            {"type": "bulletList", "content": [
                {"type": "listItem", "content": [{"type": "paragraph", "content": [{"type": "text", "text": "Chrome 120"}]}]},
                {"type": "listItem", "content": [{"type": "paragraph", "content": [{"type": "text", "text": "Mic blocked"}]}]},
            ]},
            {"type": "mediaSingle", "content": [{"type": "media", "attrs": {"id": "x"}}]},
            {"type": "paragraph", "content": [
                {"type": "text", "text": "line1"}, {"type": "hardBreak"}, {"type": "text", "text": "line2"},
            ]},
        ],
    }
    text = adf_to_text(adf)
    assert "Candidate @Ritesh cannot start test." in text
    assert "- Chrome 120" in text and "- Mic blocked" in text
    assert "line1\nline2" in text
    assert "\n\n\n" not in text


def test_adf_none_and_string():
    assert adf_to_text(None) == ""
    assert adf_to_text("  plain  text \r\n") == "plain text"


def test_field_values():
    assert field_value_to_text(None) is None
    assert field_value_to_text({"value": "Proctoring", "id": "1"}) == "Proctoring"
    assert field_value_to_text([{"value": "A"}, {"value": "B"}]) == "A, B"
    assert field_value_to_text([{"name": "Assessments"}]) == "Assessments"
    assert field_value_to_text({"value": "AI", "child": {"value": "Interview"}}) == "AI > Interview"
    assert field_value_to_text("  ") is None
    assert field_value_to_text([]) is None
