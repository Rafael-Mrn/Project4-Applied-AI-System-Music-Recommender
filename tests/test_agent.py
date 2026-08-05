"""
Tests for the agentic playlist workflow (src/agent.py).

All tests run OFFLINE and never touch the network: an autouse fixture unsets the
Gemini keys, and the LLM paths are dependency-injected where exercised.
"""

import pytest

import src.agent as agent
from src.agent import (
    SessionPlan,
    PlaylistItem,
    build_playlist,
    critique,
    energy_schedule,
    normalize_plan,
    repair,
    rule_based_plan,
    run_agent,
    MAX_REPAIR_ITERS,
)
from src.recommender import load_songs

CSV = "data/songs.csv"


@pytest.fixture(autouse=True)
def _offline_env(monkeypatch):
    """Force offline mode for every test -- no key, no network."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)


@pytest.fixture
def songs():
    return load_songs(CSV)


def _plan(songs, **overrides):
    base = dict(
        num_tracks=8, target_minutes=None, energy_trajectory="steady",
        start_energy=0.5, end_energy=0.5, min_distinct_genres=1, max_per_artist=99,
        favorite_genre="lofi", favorite_mood="chill",
    )
    base.update(overrides)
    return normalize_plan(SessionPlan(**base), songs)


# 1. Rule-based parser extracts trajectory / duration / artist cap.
def test_rule_based_plan_parses_request(songs):
    plan = rule_based_plan(
        "a 40-minute focus session that gradually winds down, no repeated artists", songs)
    assert plan.energy_trajectory == "descending"
    assert plan.max_per_artist == 1
    assert plan.target_minutes == 40.0
    assert plan.num_tracks == round(40 / agent.AVG_TRACK_MIN)  # ~11


# 2. A descending schedule is monotonically non-increasing.
def test_energy_schedule_descending_is_monotonic(songs):
    plan = _plan(songs, energy_trajectory="descending", start_energy=0.8,
                 end_energy=0.2, num_tracks=10)
    sched = energy_schedule(plan)
    assert len(sched) == 10
    assert all(sched[i] >= sched[i + 1] for i in range(len(sched) - 1))


# 3. The tempo-pacing seam fires: score_song receives a non-None prev_song for tracks 2..n.
def test_prev_song_seam_activates_tempo(songs, monkeypatch):
    seen_prev = []
    original = agent.score_song

    def spy(prefs, song, prev_song=None):
        seen_prev.append(prev_song)
        return original(prefs, song, prev_song=prev_song)

    monkeypatch.setattr(agent, "score_song", spy)

    plan = _plan(songs, num_tracks=6, favorite_genre="lofi", favorite_mood="chill")
    playlist = build_playlist(plan, songs)

    assert len(playlist) == 6
    # Track 1 uses recommend_songs (no agent.score_song). Every agent.score_song call
    # here comes from tracks 2..n and MUST have threaded a previous song.
    assert seen_prev, "expected score_song to be called for tracks 2..n"
    assert all(pv is not None for pv in seen_prev)


# 4. max_per_artist=1 yields no repeated artists.
def test_no_repeated_artists(songs):
    plan = _plan(songs, num_tracks=8, max_per_artist=1)
    playlist = build_playlist(plan, songs)
    playlist, _ = repair(plan, playlist, songs)
    artists = [it.song["artist"] for it in playlist]
    assert len(artists) == len(set(artists))


# 5. critique() flags an energy violation with the correct track index.
def test_critique_flags_energy_violation(songs):
    plan = _plan(songs, num_tracks=2, energy_trajectory="steady",
                 start_energy=0.3, end_energy=0.3, energy_tolerance=0.05)
    low = next(s for s in songs if s["energy"] <= 0.32)
    high = next(s for s in songs if s["energy"] >= 0.9)
    playlist = [
        PlaylistItem(low, 1.0, "", 0.3),
        PlaylistItem(high, 1.0, "", 0.3),   # far from target -> violation on index 1
    ]
    violations = critique(plan, playlist)
    energy_v = [v for v in violations if v.kind == "energy"]
    assert energy_v, "expected an energy violation"
    assert any(v.track_index == 1 for v in energy_v)


# 6. REPAIR always terminates within MAX_REPAIR_ITERS and never raises.
def test_repair_terminates_and_returns_residual(songs):
    plan = _plan(songs, num_tracks=8, energy_trajectory="descending",
                 start_energy=0.9, end_energy=0.1, min_distinct_genres=4, max_per_artist=1)
    playlist = build_playlist(plan, songs)
    playlist, residual = repair(plan, playlist, songs, max_iters=MAX_REPAIR_ITERS)
    assert isinstance(residual, list)          # honest report, no raise
    assert len(playlist) == plan.num_tracks


# 7. No key -> offline mode, and run_agent still returns a full playlist.
def test_no_key_runs_offline(songs):
    result = run_agent("chill lofi study set, 6 songs", csv_path=CSV)
    assert result.mode == "offline"
    assert not result.fell_back
    assert len(result.playlist) == result.plan.num_tracks
    assert result.plan.num_tracks == 6


# 8. PLAN is dependency-injected: an injected planner is used, pipeline is planner-agnostic.
def test_injected_planner_is_used(songs):
    called = {"n": 0}

    def stub_planner(request, catalog):
        called["n"] += 1
        return _plan(catalog, num_tracks=5, favorite_genre="edm",
                     favorite_mood="euphoric", energy_trajectory="ascending",
                     start_energy=0.3, end_energy=0.9)

    result = run_agent("ignored text", csv_path=CSV, planner=stub_planner)
    assert called["n"] == 1                    # the stub ran (no SDK import, no network)
    assert len(result.playlist) == 5
    assert result.plan.favorite_genre == "edm"


# 9. Infeasible constraints degrade gracefully: a playlist + honest report, no raise.
def test_infeasible_constraints_degrade_gracefully(songs):
    # Ask for more distinct genres than tracks and a 1-artist cap; normalization clamps
    # what it can and REPAIR reports the rest -- but it must never raise.
    result = run_agent(
        "3 songs, at least 3 genres, all acoustic, no repeated artists, wind down",
        csv_path=CSV)
    assert not result.fell_back
    assert len(result.playlist) >= 1
    assert isinstance(result.violations, list)


# 10. The injected critic (qualitative CHECK) is surfaced as advisory notes.
def test_injected_critic_surfaces_notes(songs):
    from src.agent import Violation

    def stub_critic(plan, playlist):
        return [Violation("llm_critique", "track 3 feels too upbeat for a wind-down")]

    result = run_agent("wind down set, 5 songs", csv_path=CSV, critic=stub_critic)
    assert any(n.kind == "llm_critique" for n in result.notes)


# 11. An ACTIONABLE critic (track_index + hint) drives a real REPAIR swap.
def test_llm_critic_drives_a_repair(songs):
    from src.agent import Violation

    def plan_stub(request, catalog):
        return _plan(catalog, num_tracks=5, energy_trajectory="steady",
                     start_energy=0.5, end_energy=0.5, favorite_genre="pop",
                     favorite_mood="happy", min_distinct_genres=1, max_per_artist=99)

    base = run_agent("x", csv_path=CSV, planner=plan_stub)  # no critic

    def critic(plan, playlist):
        return [Violation("llm_critique", "track 2 clashes",
                          track_index=1, hint="replace")]

    changed = run_agent("x", csv_path=CSV, planner=plan_stub, critic=critic)

    # The LLM directive caused track 2 to be swapped for a different song.
    assert base.playlist[1].song["id"] != changed.playlist[1].song["id"]
    # And the note records that a fix was applied.
    assert any("fixed" in n.detail for n in changed.notes)
