"""
VibeMatch -- Streamlit front-end for the agentic music recommender.

A thin UI layer over `src.agent.run_agent`. It adds no recommendation logic of its
own: every playlist on screen comes from the same PLAN -> ACT -> CHECK -> REPAIR
loop the CLI uses.

Run from the project root so relative paths resolve:
    streamlit run app.py

Two modes, selectable at the top of the page:
  * OFFLINE (default) -- deterministic keyword planner, no critique, zero network.
    Enforced by injecting `planner=rule_based_plan` and a no-op critic, so the app
    cannot reach Gemini even if GEMINI_API_KEY happens to be set.
  * AI (Gemini)       -- lets the agent auto-select its Gemini PLAN + CHECK paths.
"""

from __future__ import annotations

import copy
import logging
import os
from contextlib import contextmanager
from dataclasses import asdict, replace
from typing import Dict, List

import streamlit as st

from src.agent import (
    AVG_TRACK_MIN,
    DEFAULT_PLAN_MODEL,
    NO_ARTIST_CAP,
    TRAJECTORIES,
    PlaylistItem,
    SessionPlan,
    catalog_genres,
    catalog_moods,
    normalize_plan,
    rule_based_plan,
    run_agent,
    setup_logging,
)
from src.recommender import load_songs

CSV_PATH = "data/songs.csv"
LOG_FILE = os.path.join("logs", "agent.log")
MODE_OFFLINE = "Offline"
MODE_AI = "AI (Gemini)"
NO_CAP_LABEL = "No cap"
ARTIST_CAP_CHOICES = [1, 2, 3, 4, 5]

EXAMPLES = [
    "a 40-minute focus session that gradually winds down, no repeated artists, at least 3 genres",
    "6 songs that build up for an upbeat gym warm-up",
    "chill acoustic evening set, 30 minutes, at most 2 songs per artist",
    "8 melancholy indie tracks, steady low energy",
]


# --- Setup -------------------------------------------------------------------
def _load_dotenv_if_available() -> None:
    """Best-effort .env load so GEMINI_API_KEY can live in a local .env file."""
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except Exception:  # noqa: BLE001 - dotenv is optional
        pass


@st.cache_data(show_spinner=False)
def _catalog(csv_path: str) -> List[Dict]:
    return load_songs(csv_path)


def _has_key() -> bool:
    return bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))


# --- Log capture -------------------------------------------------------------
class _BufferHandler(logging.Handler):
    """Collects this run's agent log lines so the UI can show them verbatim."""

    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.lines: List[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(self.format(record))


@contextmanager
def _capture_agent_logs():
    handler = _BufferHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s  %(levelname)-7s %(message)s", "%H:%M:%S"))
    agent_logger = logging.getLogger("agent")
    agent_logger.addHandler(handler)
    try:
        yield handler
    finally:
        agent_logger.removeHandler(handler)


# --- Agent invocation --------------------------------------------------------
def _generate(request: str, mode: str, *, plan_override: SessionPlan | None = None):
    """Call run_agent under the selected mode and capture its logs."""
    songs = _catalog(CSV_PATH)
    offline = mode == MODE_OFFLINE or not _has_key()

    if plan_override is not None:
        # The user hand-edited the profile: pin it as the PLAN step for both modes.
        frozen = copy.deepcopy(plan_override)
        planner = lambda _req, catalog: normalize_plan(copy.deepcopy(frozen), catalog)  # noqa: E731
    elif offline:
        planner = rule_based_plan
    else:
        planner = None  # let the agent choose its Gemini path

    critic = (lambda _p, _pl: []) if offline else None

    with _capture_agent_logs() as buffer:
        # The injected planner/critic bypass the agent's own mode logging, so state it here.
        logging.getLogger("agent").info(
            "UI: mode=%s | planner=%s | critique=%s | request=%r",
            "offline" if offline else "hybrid (Gemini)",
            "edited profile" if plan_override is not None else ("rule-based" if offline else "auto"),
            "disabled" if offline else "auto",
            request,
        )
        result = run_agent(request, csv_path=CSV_PATH, planner=planner, critic=critic, verbose=True)

    st.session_state.result = result
    st.session_state.logs = buffer.lines
    st.session_state.ran_request = request
    st.session_state.ran_offline = offline
    st.session_state.songs = songs
    # Widget state can't be written after its widget has rendered this run, so queue it
    # and let the next run seed the editor.
    if result.plan is not None:
        st.session_state.pending_profile = result.plan


def _seed_profile_widgets(plan: SessionPlan, songs: List[Dict]) -> None:
    """Push a plan into the profile editor's widget state, clamped to widget ranges."""
    genres = sorted(catalog_genres(songs))
    moods = sorted(catalog_moods(songs))
    st.session_state.pf_num_tracks = max(1, min(int(plan.num_tracks), len(songs)))
    st.session_state.pf_trajectory = (
        plan.energy_trajectory if plan.energy_trajectory in TRAJECTORIES else "steady"
    )
    st.session_state.pf_start = float(plan.start_energy)
    st.session_state.pf_end = float(plan.end_energy)
    st.session_state.pf_genre = plan.favorite_genre if plan.favorite_genre in genres else genres[0]
    st.session_state.pf_mood = plan.favorite_mood if plan.favorite_mood in moods else moods[0]
    st.session_state.pf_min_genres = max(1, min(int(plan.min_distinct_genres), len(genres)))
    # max_per_artist can be the "no cap" sentinel, or a value larger than the picker offers.
    cap = int(plan.max_per_artist)
    st.session_state.pf_max_artist = cap if cap in ARTIST_CAP_CHOICES else NO_CAP_LABEL
    st.session_state.pf_acoustic = float(plan.target_acousticness)
    st.session_state.pf_tolerance = float(plan.energy_tolerance)


# --- Small render helpers ----------------------------------------------------
def _chip(text: str, tone: str = "neutral") -> str:
    return f'<span class="vm-chip vm-{tone}">{text}</span>'


def _bar(value: float, tone: str = "energy") -> str:
    pct = max(0.0, min(1.0, float(value))) * 100
    return (
        f'<div class="vm-bar"><div class="vm-bar-fill vm-{tone}-fill" '
        f'style="width:{pct:.0f}%"></div></div>'
    )


CSS = """
<style>
.vm-chip {display:inline-block; padding:2px 10px; margin:0 6px 4px 0; border-radius:999px;
          font-size:0.75rem; font-weight:600; letter-spacing:.02em; border:1px solid transparent;}
.vm-neutral {background:rgba(128,128,128,.15); border-color:rgba(128,128,128,.35);}
.vm-genre   {background:rgba(99,102,241,.16); border-color:rgba(99,102,241,.45); color:#818cf8;}
.vm-mood    {background:rgba(236,72,153,.14); border-color:rgba(236,72,153,.42); color:#f472b6;}
.vm-ok      {background:rgba(34,197,94,.15);  border-color:rgba(34,197,94,.45);  color:#4ade80;}
.vm-warn    {background:rgba(245,158,11,.15); border-color:rgba(245,158,11,.45); color:#fbbf24;}
.vm-bar {height:6px; border-radius:999px; background:rgba(128,128,128,.20); overflow:hidden; margin-top:6px;}
.vm-bar-fill {height:100%; border-radius:999px;}
.vm-energy-fill {background:linear-gradient(90deg,#6366f1,#ec4899);}
.vm-score-fill  {background:linear-gradient(90deg,#22c55e,#84cc16);}
.vm-rank {font-size:1.4rem; font-weight:700; opacity:.35; line-height:1;}
.vm-title {font-size:1.02rem; font-weight:650; margin:0;}
.vm-artist {opacity:.7; font-size:.86rem; margin:0 0 6px 0;}
.vm-because {font-size:.80rem; opacity:.65; margin-top:6px; font-style:italic;}
.vm-mode-badge {display:inline-block; padding:6px 16px; border-radius:999px; font-weight:700;
                font-size:.85rem; letter-spacing:.04em;}
.vm-badge-offline {background:rgba(56,189,248,.14); border:1px solid rgba(56,189,248,.5); color:#38bdf8;}
.vm-badge-ai {background:rgba(168,85,247,.16); border:1px solid rgba(168,85,247,.55); color:#c084fc;}
.vm-metric-label {font-size:.72rem; text-transform:uppercase; letter-spacing:.08em; opacity:.6;}
</style>
"""


# --- Sections ----------------------------------------------------------------
def section_mode() -> str:
    st.markdown("### 1 · Mode")
    left, right = st.columns([1, 2], vertical_alignment="center")

    with left:
        mode = st.segmented_control(
            "Runtime mode",
            options=[MODE_OFFLINE, MODE_AI],
            default=MODE_OFFLINE,
            key="mode",
            label_visibility="collapsed",
        ) or MODE_OFFLINE

    key_present = _has_key()
    effective_offline = mode == MODE_OFFLINE or not key_present

    with right:
        if effective_offline:
            st.markdown(
                '<span class="vm-mode-badge vm-badge-offline">● OFFLINE</span>'
                '&nbsp;&nbsp;<span style="opacity:.7">deterministic parser · no network calls</span>',
                unsafe_allow_html=True,
            )
        else:
            model = os.getenv("GEMINI_MODEL", DEFAULT_PLAN_MODEL)
            st.markdown(
                '<span class="vm-mode-badge vm-badge-ai">✦ AI (GEMINI)</span>'
                f'&nbsp;&nbsp;<span style="opacity:.7">PLAN + CHECK via <code>{model}</code></span>',
                unsafe_allow_html=True,
            )

    if mode == MODE_AI and not key_present:
        st.warning(
            "No `GEMINI_API_KEY` found (checked the environment and `.env`), so this run stays "
            "**offline**. Add the key to `.env` in the project root and restart the app to enable "
            "the Gemini PLAN and CHECK steps."
        )
    elif mode == MODE_OFFLINE and key_present:
        st.caption(
            "A Gemini key is available but unused — Offline mode injects the deterministic planner "
            "and a no-op critic, so nothing leaves your machine."
        )
    return mode


def section_query(mode: str) -> None:
    st.markdown("### 2 · Describe the session")

    with st.expander("How to phrase your request", expanded=False):
        st.markdown(
            """
The planner reads plain English. Phrases it understands:

| You write | It sets |
| --- | --- |
| `40 minutes`, `30-min` | target duration → track count (≈3.5 min/track) |
| `8 songs`, `6 tracks` | exact track count |
| `winds down`, `cool down`, `mellow out` | **descending** energy |
| `build up`, `ramp up`, `warm-up`, `hype` | **ascending** energy |
| `high energy` / `chill`, `study`, `calm` | steady high / steady low energy |
| `no repeated artists` | max 1 song per artist |
| `at most 2 per artist` | artist cap of 2 |
| `at least 3 genres`, `eclectic`, `diverse` | minimum distinct genres |
| any genre or mood in the catalog (`lofi`, `melancholy`, …) | seeds taste preferences |
| `acoustic` / `electronic` | acousticness target |

Anything it can't parse falls back to a sensible default — and you can always fix it
by hand in the **User profile** section below.
            """
        )

    if "pending_request" in st.session_state:
        st.session_state.request = st.session_state.pop("pending_request")

    st.text_area(
        "Your request",
        key="request",
        height=90,
        placeholder=EXAMPLES[0],
        help="Free text. Duration or track count, energy shape, and diversity limits all work.",
    )

    st.caption("Try one of these:")
    cols = st.columns(len(EXAMPLES))
    for idx, (col, example) in enumerate(zip(cols, EXAMPLES)):
        short = example if len(example) <= 34 else example[:31].rstrip() + "…"
        if col.button(short, key=f"ex_{idx}", help=example, width="stretch"):
            st.session_state.pending_request = example
            st.rerun()

    go = st.button("🎧 Build playlist", type="primary", width="stretch")
    if go:
        request = (st.session_state.get("request") or "").strip() or EXAMPLES[0]
        with st.spinner("Running PLAN → ACT → CHECK → REPAIR…"):
            _generate(request, mode)
        st.rerun()


def section_profile(mode: str) -> None:
    st.markdown("### 3 · User profile")
    result = st.session_state.get("result")

    if result is None:
        st.info("Build a playlist above and the profile the agent inferred will appear here.")
        return
    if result.plan is None:
        st.error(
            "The agent fell back to a plain top-k recommendation, so there is no structured "
            "profile to show or edit. See the logs below for the cause."
        )
        return

    songs = st.session_state.songs
    genres = sorted(catalog_genres(songs))
    moods = sorted(catalog_moods(songs))
    plan: SessionPlan = result.plan

    if "pending_profile" in st.session_state:
        _seed_profile_widgets(st.session_state.pop("pending_profile"), songs)

    st.caption(
        f"Parsed from your request by the **{'Gemini' if not st.session_state.ran_offline else 'rule-based'}** "
        "planner. Edit anything and rebuild — your values are used verbatim as the PLAN step."
    )

    with st.form("profile_form", border=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.number_input("Number of tracks", 1, len(songs), key="pf_num_tracks", step=1)
            st.selectbox("Favorite genre", genres, key="pf_genre")
            st.selectbox("Favorite mood", moods, key="pf_mood")
        with c2:
            st.selectbox("Energy trajectory", list(TRAJECTORIES), key="pf_trajectory")
            st.slider("Start energy", 0.0, 1.0, key="pf_start", step=0.01)
            st.slider("End energy", 0.0, 1.0, key="pf_end", step=0.01)
            st.caption("For *steady* the agent averages the two; direction is enforced for the others.")
        with c3:
            st.slider("Minimum distinct genres", 1, len(genres), key="pf_min_genres")
            st.selectbox(
                "Max songs per artist",
                ARTIST_CAP_CHOICES + [NO_CAP_LABEL],
                key="pf_max_artist",
                help="1 = no repeated artists.",
            )
            st.slider("Target acousticness", 0.0, 1.0, key="pf_acoustic", step=0.01)
            st.slider(
                "Energy tolerance",
                0.02,
                0.50,
                key="pf_tolerance",
                step=0.01,
                help="How far a track's energy may sit from its scheduled target before CHECK flags it.",
            )

        b1, b2 = st.columns(2)
        rebuild = b1.form_submit_button(
            "🔁 Rebuild with this profile", type="primary", width="stretch"
        )
        reset = b2.form_submit_button("↺ Reset to the agent's values", width="stretch")

    if reset:
        st.session_state.pending_profile = plan
        st.rerun()

    if rebuild:
        cap = st.session_state.pf_max_artist
        edited = replace(
            plan,
            num_tracks=int(st.session_state.pf_num_tracks),
            target_minutes=None,
            energy_trajectory=st.session_state.pf_trajectory,
            start_energy=float(st.session_state.pf_start),
            end_energy=float(st.session_state.pf_end),
            min_distinct_genres=int(st.session_state.pf_min_genres),
            max_per_artist=NO_ARTIST_CAP if cap == NO_CAP_LABEL else int(cap),
            favorite_genre=st.session_state.pf_genre,
            favorite_mood=st.session_state.pf_mood,
            target_acousticness=float(st.session_state.pf_acoustic),
            energy_tolerance=float(st.session_state.pf_tolerance),
        )
        with st.spinner("Rebuilding from your edited profile…"):
            _generate(st.session_state.ran_request, mode, plan_override=edited)
        st.rerun()

    with st.expander("Raw plan (what the agent actually used)"):
        st.json(asdict(result.plan))


def section_playlist() -> None:
    st.markdown("### 4 · Your playlist")
    result = st.session_state.get("result")
    if result is None:
        st.info("Nothing generated yet.")
        return

    playlist: List[PlaylistItem] = result.playlist
    if not playlist:
        st.error("The agent returned an empty playlist. Check the logs below.")
        return

    n = len(playlist)
    minutes = n * AVG_TRACK_MIN
    energies = [it.song["energy"] for it in playlist]
    genres = {it.song["genre"] for it in playlist}
    artists = {it.song["artist"] for it in playlist}
    avg_score = sum(it.score for it in playlist) / n

    m = st.columns(6)
    m[0].metric("Songs", n)
    m[1].metric(
        "Duration",
        f"{minutes:g} min",
        help=f"Estimated at {AVG_TRACK_MIN} min/track — the catalog has no track-length column.",
    )
    m[2].metric("Genres", len(genres))
    m[3].metric("Artists", len(artists))
    m[4].metric("Avg energy", f"{sum(energies) / n:.2f}")
    m[5].metric("Avg fit", f"{avg_score:.2f}", help="Mean recommender score across the playlist (0–1).")

    if result.fell_back:
        st.warning("⚠️ Safe fallback: this is a plain top-k list, not an agent-planned session.")

    st.markdown("#### Energy flow")
    st.caption("Solid line = the energy the agent scheduled; the other = what the catalog actually delivered.")
    st.line_chart(
        {
            "scheduled target": [it.target_energy for it in playlist],
            "actual energy": energies,
        },
        height=200,
    )

    st.markdown("#### Tracks")
    for i, item in enumerate(playlist, start=1):
        s = item.song
        with st.container(border=True):
            c_rank, c_main, c_stats = st.columns([0.5, 6, 2.6], vertical_alignment="center")
            c_rank.markdown(f'<div class="vm-rank">{i:02d}</div>', unsafe_allow_html=True)
            c_main.markdown(
                f'<p class="vm-title">{s["title"]}</p>'
                f'<p class="vm-artist">{s["artist"]}</p>'
                + _chip(s["genre"], "genre")
                + _chip(s["mood"], "mood")
                + _chip(f'{s["tempo_bpm"]} BPM')
                + _chip(f'valence {s["valence"]:.2f}')
                + _chip(f'dance {s["danceability"]:.2f}')
                + f'<p class="vm-because">because: {item.explanation}</p>',
                unsafe_allow_html=True,
            )
            c_stats.markdown(
                f'<div class="vm-metric-label">energy {s["energy"]:.2f} '
                f'<span style="opacity:.55">(target {item.target_energy:.2f})</span></div>'
                + _bar(s["energy"])
                + f'<div class="vm-metric-label" style="margin-top:10px">fit {item.score:.2f}</div>'
                + _bar(item.score, "score"),
                unsafe_allow_html=True,
            )

    left, right = st.columns(2)
    with left:
        st.markdown("#### Unmet constraints")
        if result.violations:
            for v in result.violations:
                st.markdown(f'{_chip(v.kind, "warn")} {v.detail}', unsafe_allow_html=True)
            st.caption("Reported honestly rather than hidden — the catalog could not satisfy these.")
        else:
            st.markdown(_chip("all constraints satisfied", "ok"), unsafe_allow_html=True)
    with right:
        st.markdown("#### AI critique notes")
        if result.notes:
            for note in result.notes:
                where = f"track {note.track_index + 1}" if note.track_index is not None else "overall"
                st.markdown(f'{_chip(where)} {note.detail}', unsafe_allow_html=True)
        elif st.session_state.get("ran_offline"):
            st.caption("Offline mode — no qualitative critique runs.")
        else:
            st.markdown(_chip("Gemini raised no issues", "ok"), unsafe_allow_html=True)

    st.download_button(
        "⬇ Export playlist as CSV",
        data="\n".join(
            ["position,title,artist,genre,mood,energy,score"]
            + [
                f'{i},"{it.song["title"]}","{it.song["artist"]}",{it.song["genre"]},'
                f'{it.song["mood"]},{it.song["energy"]},{it.score:.4f}'
                for i, it in enumerate(playlist, start=1)
            ]
        ),
        file_name="vibematch_playlist.csv",
        mime="text/csv",
    )


def section_catalog() -> None:
    st.markdown("### 5 · Song catalog")
    songs = _catalog(CSV_PATH)
    genres = sorted({s["genre"] for s in songs})
    moods = sorted({s["mood"] for s in songs})

    with st.expander(f"Browse all {len(songs)} songs in `{CSV_PATH}`", expanded=False):
        f1, f2, f3 = st.columns([2, 2, 3])
        pick_genres = f1.multiselect("Genre", genres, placeholder="All genres")
        pick_moods = f2.multiselect("Mood", moods, placeholder="All moods")
        query = f3.text_input("Search title or artist", placeholder="e.g. Neon")
        lo, hi = st.slider("Energy range", 0.0, 1.0, (0.0, 1.0), step=0.01)

        rows = [
            s
            for s in songs
            if (not pick_genres or s["genre"] in pick_genres)
            and (not pick_moods or s["mood"] in pick_moods)
            and lo <= s["energy"] <= hi
            and (not query or query.lower() in f'{s["title"]} {s["artist"]}'.lower())
        ]

        st.caption(f"{len(rows)} of {len(songs)} songs")
        st.dataframe(
            rows,
            width="stretch",
            hide_index=True,
            column_config={
                "id": st.column_config.NumberColumn("ID", width="small"),
                "title": "Title",
                "artist": "Artist",
                "genre": "Genre",
                "mood": "Mood",
                "energy": st.column_config.ProgressColumn("Energy", min_value=0.0, max_value=1.0, format="%.2f"),
                "tempo_bpm": st.column_config.NumberColumn("BPM", format="%d"),
                "valence": st.column_config.ProgressColumn("Valence", min_value=0.0, max_value=1.0, format="%.2f"),
                "danceability": st.column_config.ProgressColumn("Dance", min_value=0.0, max_value=1.0, format="%.2f"),
                "acousticness": st.column_config.ProgressColumn("Acoustic", min_value=0.0, max_value=1.0, format="%.2f"),
            },
        )


def section_logs() -> None:
    st.markdown("### 6 · Logs")
    lines: List[str] = st.session_state.get("logs", [])

    tab_run, tab_file = st.tabs(["This run", f"Full log file (`{LOG_FILE}`)"])

    with tab_run:
        if lines:
            st.caption(f"{len(lines)} entries captured from the `agent` logger during the last build.")
            st.code("\n".join(lines), language="log")
            st.download_button("⬇ Download this run's log", "\n".join(lines), "vibematch_run.log")
        else:
            st.info("No run logged yet — build a playlist to see the PLAN/ACT/CHECK/REPAIR trace.")

    with tab_file:
        try:
            with open(LOG_FILE, encoding="utf-8") as fh:
                content = fh.read()
        except OSError:
            content = ""
        if content:
            tail = content.splitlines()[-400:]
            st.caption(f"Showing the last {len(tail)} lines.")
            st.code("\n".join(tail), language="log")
        else:
            st.info(f"`{LOG_FILE}` is empty or not created yet.")


# --- Main --------------------------------------------------------------------
def main() -> None:
    st.set_page_config(page_title="VibeMatch", page_icon="🎧", layout="wide")
    _load_dotenv_if_available()
    setup_logging(verbose=True)
    st.markdown(CSS, unsafe_allow_html=True)

    st.title("🎧 VibeMatch")
    st.caption(
        "An agentic music recommender: free-text request → **PLAN → ACT → CHECK → REPAIR** → "
        "a validated playlist. The rule-based scoring engine underneath is untouched; the agent "
        "only steers it."
    )

    mode = section_mode()
    st.divider()
    section_query(mode)
    st.divider()
    section_profile(mode)
    st.divider()
    section_playlist()
    st.divider()
    section_catalog()
    st.divider()
    section_logs()


if __name__ == "__main__":
    main()
