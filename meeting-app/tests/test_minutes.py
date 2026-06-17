"""Robust extraction of action items from the platform LLM's markdown reply."""

from app.minutes import parse_action_items


def test_filters_headers_and_preamble_keeps_bullets():
    text = (
        "**Action Items**\n\n"
        "Here is what we agreed:\n\n"
        "* **Roy:** wire the summarizer tests\n"
        "* **Bot:** review the PR by Friday\n"
    )
    assert parse_action_items(text) == [
        "Roy: wire the summarizer tests",
        "Bot: review the PR by Friday",
    ]


def test_numbered_lists():
    assert parse_action_items("1. First task\n2) Second task") == ["First task", "Second task"]


def test_dash_and_unicode_bullets():
    assert parse_action_items("- alpha\n• beta\n* gamma") == ["alpha", "beta", "gamma"]


def test_strips_markdown_emphasis_and_code():
    assert parse_action_items("- ship `the_thing` and *follow up*") == ["ship the_thing and follow up"]


def test_no_items_returns_empty():
    # the degenerate LLM reply (e.g. empty transcript → "please provide the transcript")
    assert parse_action_items("Please provide the transcript so I can extract action items.") == []


def test_empty_and_none_safe():
    assert parse_action_items("") == []
    assert parse_action_items(None) == []
