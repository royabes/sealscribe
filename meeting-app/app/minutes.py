"""Parse the platform LLM's free-form markdown reply into structured minutes fields.

LLMs return action items as a markdown bulleted/numbered list, often wrapped in
headers ("**Action Items**") and preamble ("Here is what we agreed:"). We extract
ONLY the list items and strip markdown — so headers, preamble, and the degenerate
"please provide the transcript" reply don't leak in as fake action items.
"""

import re

_BULLET = re.compile(r"^\s*(?:[-*•‣◦–]|\d+[.)])\s+")
_BOLD = re.compile(r"\*\*(.+?)\*\*")
_ITALIC = re.compile(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)")
_CODE = re.compile(r"`(.+?)`")


def _strip_markdown(s: str) -> str:
    s = _BOLD.sub(r"\1", s)
    s = _CODE.sub(r"\1", s)
    s = _ITALIC.sub(r"\1", s)
    return s.strip()


def parse_action_items(text: str | None) -> list[str]:
    """Extract action items from an LLM markdown reply: only bulleted/numbered
    lines, markdown-stripped, skipping headers / preamble / empties."""
    items: list[str] = []
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not _BULLET.match(line):
            continue  # only list items are action items (skip headers & prose)
        item = _strip_markdown(_BULLET.sub("", line, count=1))
        if item:
            items.append(item)
    return items
