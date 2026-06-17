"""Agent-team routing (M3) — a config-driven extension seam for the consultant.

A "team" specializes the Facilitator for a topic: a set of routing keywords + a system-prompt
suffix (and an optional model override). `route()` scores the transcript window against
each team's keywords and returns the best match (or the default). Adding a team is data
(data/personas.yaml), not code.

IMPORTANT: routing must only ever see REDACTED text — that invariant is enforced where
route's suffix is applied, inside PlatformClient.frontier_chat (after redaction).
"""

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Team:
    name: str
    keywords: tuple = ()
    system_suffix: str = ""
    model: str | None = None


@dataclass(frozen=True)
class TeamRegistry:
    teams: dict          # name -> Team
    default: str

    def route(self, text: str) -> Team:
        """Pick the team whose keywords best match `text`; ties/none → the default."""
        text = text or ""
        best, best_score = None, 0
        for name, team in self.teams.items():
            if name == self.default or not team.keywords:
                continue
            score = sum(
                1 for kw in team.keywords
                if re.search(rf"\b{re.escape(kw)}\b", text, re.IGNORECASE)
            )
            if score > best_score:
                best, best_score = team, score
        return best or self.teams[self.default]


def load_teams(path) -> TeamRegistry:
    """Load the team registry from a YAML file. A missing/empty file yields a single
    inert 'consultant' default (the seam is wired; adding teams is just data)."""
    import yaml

    p = Path(path)
    if not p.is_file():
        return TeamRegistry(teams={"consultant": Team("consultant")}, default="consultant")
    data = yaml.safe_load(p.read_text()) or {}
    default = data.get("default", "consultant")
    teams: dict = {}
    for name, spec in (data.get("teams") or {}).items():
        spec = spec or {}
        teams[name] = Team(
            name=name,
            keywords=tuple(spec.get("keywords") or []),
            system_suffix=(spec.get("system_suffix") or "").strip(),
            model=spec.get("model"),
        )
    if default not in teams:
        teams[default] = Team(default)
    return TeamRegistry(teams=teams, default=default)
