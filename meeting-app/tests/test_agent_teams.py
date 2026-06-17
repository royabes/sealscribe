"""Agent-team routing registry (M3). Teams are config-driven (data/personas.yaml);
route() picks a team by keyword score over the transcript window. Adding a team is data,
not code. Routing always runs on REDACTED text (enforced in frontier_chat, tested there)."""

from app.agent_teams import Team, TeamRegistry, load_teams


def _reg():
    return TeamRegistry(
        teams={
            "consultant": Team("consultant", ()),
            "engineering": Team("engineering", ("engineering", "migration", "downtime"), "ENGINEERING FOCUS"),
            "budget": Team("budget", ("spend", "budget", "EAC"), "BUDGET FOCUS"),
        },
        default="consultant",
    )


def test_route_picks_team_by_keyword_score():
    r = _reg()
    assert r.route("we hit downtime on the migration run").name == "engineering"
    assert r.route("the spend budget is over by 10 percent").name == "budget"


def test_route_falls_back_to_default_when_no_match():
    assert _reg().route("let's talk about the lunch order").name == "consultant"


def test_route_is_case_insensitive_and_word_bounded():
    r = _reg()
    assert r.route("ENGINEERING update this morning").name == "engineering"
    assert r.route("just an arbitrary aside").name == "consultant"  # 'bit'/'spend' substrings don't false-match


def test_load_teams_from_yaml(tmp_path):
    p = tmp_path / "personas.yaml"
    p.write_text(
        "default: consultant\n"
        "teams:\n"
        "  consultant: {keywords: [], system_suffix: ''}\n"
        "  security:\n"
        "    keywords: [safety, permit]\n"
        "    system_suffix: 'security focus'\n"
    )
    reg = load_teams(str(p))
    assert reg.default == "consultant"
    assert reg.route("check the permit and the safety barrier").name == "security"
    assert reg.teams["security"].system_suffix == "security focus"


def test_load_teams_missing_file_returns_single_default(tmp_path):
    reg = load_teams(str(tmp_path / "nope.yaml"))
    assert reg.default in reg.teams
    assert reg.route("anything at all").name == reg.default
