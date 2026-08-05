"""
Agentic playlist workflow layered over the rule-based recommender.

Turns a free-text session request (e.g. "a 40-minute focus session that gradually
winds down, no repeated artists, at least 3 genres") into a validated, self-corrected
playlist via a PLAN -> ACT -> CHECK -> REPAIR loop.

Runtime is HYBRID:
  * Fully offline / deterministic by default.
  * Uses the Google Gemini API for the PLAN step (free text -> structured plan) and a
    qualitative CHECK critique, but ONLY when GEMINI_API_KEY (or GOOGLE_API_KEY) is set
    and `google-genai` is installed. It never crashes offline and never touches the
    network on the default path.

The scoring engine in `recommender.py` is reused untouched -- this module only
orchestrates it, steering `target_energy`, `prev_song`, and artist exclusions between
calls. In particular, tracks 2..n are scored with `prev_song`, activating the tempo
pacing feature that nothing else in the project exercises.
"""

from __future__ import annotations

import logging
import os
import re
from collections import Counter
from dataclasses import dataclass, field, asdict
from typing import Callable, Dict, List, Optional, Tuple

from src.recommender import load_songs, score_song, recommend_songs
from src import recommender  # for the internal _tiebreak_score reuse

# --- Constants ---------------------------------------------------------------
AVG_TRACK_MIN = 3.5               # no length column in the CSV; documented assumption
MAX_REPAIR_ITERS = 8              # guardrail: bounded self-correction loop
# Model for the Gemini PLAN + CHECK steps. Overridable via the GEMINI_MODEL env var
# (or a line in .env) so you can switch models without editing code. Read at call time
# (see _plan_model) so a value in .env -- loaded after import -- is still respected.
DEFAULT_PLAN_MODEL = "gemini-flash-latest"
DEFAULT_ENERGY_TOLERANCE = 0.12
NO_ARTIST_CAP = 999               # sentinel "no cap" (clamped to num_tracks in normalize)
TRAJECTORIES = ("descending", "ascending", "steady")
FALLBACK_K = 8

logger = logging.getLogger("agent")


# --- Data structures ---------------------------------------------------------
@dataclass
class SessionPlan:
    """Structured session request. Both parser paths emit this exact shape."""
    num_tracks: int
    target_minutes: Optional[float]
    energy_trajectory: str            # "descending" | "ascending" | "steady"
    start_energy: float               # seed for track 1
    end_energy: float                 # seed for last track
    min_distinct_genres: int
    max_per_artist: int               # 1 => "no repeated artists"
    favorite_genre: str
    favorite_mood: str
    target_acousticness: float = 0.5
    energy_tolerance: float = DEFAULT_ENERGY_TOLERANCE
    raw_request: str = ""

    def user_prefs_at(self, energy: float) -> Dict:
        """Adapt this plan to the dict shape the recommender's scorer expects."""
        return {
            "favorite_genre": self.favorite_genre,
            "favorite_mood": self.favorite_mood,
            "target_energy": energy,
            "target_acousticness": self.target_acousticness,
            "target_valence": 0.5,
            "target_danceability": 0.5,
        }


@dataclass
class PlaylistItem:
    song: Dict
    score: float
    explanation: str
    target_energy: float


@dataclass
class Violation:
    kind: str                      # "length"|"energy"|"trajectory"|"genres"|"artist"|"llm_critique"|"fallback"
    detail: str
    track_index: Optional[int] = None   # None => global / advisory (not auto-repairable)
    hint: Optional[str] = None          # LLM fix directive: "replace"|"change_mood"|"change_genre"


@dataclass
class AgentResult:
    plan: Optional[SessionPlan]
    playlist: List[PlaylistItem]
    violations: List[Violation]    # residual deterministic violations after REPAIR
    notes: List[Violation]         # advisory qualitative notes (Gemini critique)
    mode: str                      # "offline" | "hybrid (Gemini)"
    fell_back: bool = False        # True if the safe top-k fallback ran


# --- Logging -----------------------------------------------------------------
def setup_logging(verbose: bool = False) -> logging.Logger:
    """Idempotent logger setup: console (INFO / DEBUG if verbose) + logs/agent.log (DEBUG)."""
    console_level = logging.DEBUG if verbose else logging.INFO
    if getattr(logger, "_agent_configured", False):
        for h in logger.handlers:
            if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler):
                h.setLevel(console_level)
        return logger

    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")

    console = logging.StreamHandler()  # stderr
    console.setLevel(console_level)
    console.setFormatter(fmt)
    logger.addHandler(console)

    try:
        os.makedirs("logs", exist_ok=True)
        fileh = logging.FileHandler(os.path.join("logs", "agent.log"), encoding="utf-8")
        fileh.setLevel(logging.DEBUG)
        fileh.setFormatter(fmt)
        logger.addHandler(fileh)
    except OSError as exc:  # never let logging setup crash the agent
        logger.warning("Could not open log file (%s); logging to console only", exc)

    logger.propagate = False
    logger._agent_configured = True  # type: ignore[attr-defined]
    return logger


# --- Catalog helpers ---------------------------------------------------------
def catalog_genres(songs: List[Dict]) -> List[str]:
    # Longest first so multi-word genres ("indie pop", "hip hop") match before "pop".
    return sorted({s["genre"] for s in songs}, key=len, reverse=True)


def catalog_moods(songs: List[Dict]) -> List[str]:
    return sorted({s["mood"] for s in songs}, key=len, reverse=True)


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


# --- Energy schedule ---------------------------------------------------------
def energy_schedule(plan: SessionPlan) -> List[float]:
    """Per-track energy targets ACT steers toward."""
    n = max(1, plan.num_tracks)
    if n == 1:
        return [_clamp(plan.start_energy)]
    if plan.energy_trajectory == "steady":
        mid = _clamp((plan.start_energy + plan.end_energy) / 2.0)
        return [mid] * n
    step = (plan.end_energy - plan.start_energy) / (n - 1)
    return [_clamp(plan.start_energy + step * i) for i in range(n)]


# --- Normalization (shared by both parser paths) -----------------------------
def normalize_plan(plan: SessionPlan, songs: List[Dict]) -> SessionPlan:
    """Clamp/repair a plan into a valid, satisfiable shape. Never raises."""
    catalog_size = len(songs)
    genres = {s["genre"] for s in songs}

    # Trajectory
    if plan.energy_trajectory not in TRAJECTORIES:
        plan.energy_trajectory = "steady"

    # Energies in [0, 1]
    plan.start_energy = _clamp(plan.start_energy)
    plan.end_energy = _clamp(plan.end_energy)
    plan.target_acousticness = _clamp(plan.target_acousticness)
    plan.energy_tolerance = _clamp(plan.energy_tolerance, 0.02, 0.5)

    # Keep the trajectory direction consistent with start/end
    if plan.energy_trajectory == "descending" and plan.start_energy < plan.end_energy:
        plan.start_energy, plan.end_energy = plan.end_energy, plan.start_energy
    if plan.energy_trajectory == "ascending" and plan.start_energy > plan.end_energy:
        plan.start_energy, plan.end_energy = plan.end_energy, plan.start_energy

    # Resolve track count (0/None => derive from minutes; else default)
    if not plan.num_tracks or plan.num_tracks <= 0:
        if plan.target_minutes and plan.target_minutes > 0:
            plan.num_tracks = max(1, round(plan.target_minutes / AVG_TRACK_MIN))
        else:
            plan.num_tracks = 8
    plan.num_tracks = max(1, min(int(plan.num_tracks), catalog_size))

    # Diversity constraints (soft, but clamped to what's achievable)
    plan.min_distinct_genres = max(1, min(int(plan.min_distinct_genres),
                                          plan.num_tracks, len(genres)))
    if not plan.max_per_artist or plan.max_per_artist <= 0:
        plan.max_per_artist = NO_ARTIST_CAP
    plan.max_per_artist = max(1, min(int(plan.max_per_artist), plan.num_tracks))

    # Seeds must exist somewhere; default gently if empty
    if not plan.favorite_genre:
        plan.favorite_genre = "pop"
    if not plan.favorite_mood:
        plan.favorite_mood = "chill"
    return plan


# --- Deterministic keyword parser (offline PLAN) -----------------------------
_MOOD_SYNONYMS = {
    "focus": "focused", "study": "focused", "studying": "focused", "concentrate": "focused",
    "relax": "relaxed", "relaxing": "relaxed",
    "sad": "melancholy", "down": "melancholy", "somber": "melancholy",
    "joyful": "happy", "cheerful": "happy",
    "mellow": "chill", "sleepy": "chill", "sleep": "chill",
    "love": "romantic",
    "hype": "energetic", "pumped": "energetic", "workout": "energetic", "gym": "energetic",
    "angry": "aggressive",
}


def rule_based_plan(request: str, songs: List[Dict]) -> SessionPlan:
    """Deterministic keyword/regex parser. Offline PLAN path."""
    text = (request or "").lower()
    genres = catalog_genres(songs)
    moods = catalog_moods(songs)

    # Trajectory
    desc = any(w in text for w in
               ("wind down", "winds down", "wind-down", "cool down", "cooldown",
                "ramp down", "slower", "calm down", "mellow out", "descend", "wind"))
    asc = any(w in text for w in
              ("build up", "builds up", "ramp up", "ramp-up", "warm up", "warm-up",
               "hype", "energize", "pump up", "get going", "ascend", "intensify"))
    if desc and not asc:
        trajectory, start_e, end_e = "descending", 0.75, 0.28
    elif asc and not desc:
        trajectory, start_e, end_e = "ascending", 0.30, 0.85
    else:
        base = 0.55
        if any(w in text for w in ("high energy", "intense", "workout", "gym", "hype", "party")):
            base = 0.80
        elif any(w in text for w in ("low energy", "calm", "chill", "sleep", "study", "focus", "quiet")):
            base = 0.35
        trajectory, start_e, end_e = "steady", base, base

    # Genre seed (longest-first so "indie pop" beats "pop")
    favorite_genre = ""
    for g in genres:
        if g in text:
            favorite_genre = g
            break

    # Mood seed: direct catalog mood, then synonym map
    favorite_mood = ""
    for m in moods:
        if m in text:
            favorite_mood = m
            break
    if not favorite_mood:
        for word, mapped in _MOOD_SYNONYMS.items():
            if word in text:
                favorite_mood = mapped
                break

    # Acousticness
    if "acoustic" in text or "unplugged" in text:
        acousticness = 0.8
    elif "electronic" in text or "produced" in text or "synth" in text:
        acousticness = 0.2
    else:
        acousticness = 0.5

    # Track count / duration
    minutes = None
    m = re.search(r"(\d+)\s*-?\s*(?:min|mins|minute|minutes)\b", text)
    if m:
        minutes = float(m.group(1))
    num_tracks = 0
    m = re.search(r"(\d+)\s*(?:songs?|tracks?)\b", text)
    if m:
        num_tracks = int(m.group(1))

    # Distinct genres
    min_genres = 1
    m = re.search(r"(?:at least|>=|min(?:imum)?)?\s*(\d+)\s*(?:distinct\s+)?genres?\b", text)
    if m:
        min_genres = int(m.group(1))
    elif any(w in text for w in ("variety", "diverse", "mix of genres", "different genres", "eclectic")):
        min_genres = 3

    # Artist cap
    if re.search(r"no\s+(?:repeated|repeat|repeating|duplicate)\s+artists?", text) or \
       any(w in text for w in ("different artists", "unique artists", "no artist repeats")):
        max_per_artist = 1
    else:
        m = re.search(r"(?:at most|max(?:imum)?)\s*(\d+)\s*(?:songs?\s+)?per\s+artist", text)
        max_per_artist = int(m.group(1)) if m else NO_ARTIST_CAP

    plan = SessionPlan(
        num_tracks=num_tracks,
        target_minutes=minutes,
        energy_trajectory=trajectory,
        start_energy=start_e,
        end_energy=end_e,
        min_distinct_genres=min_genres,
        max_per_artist=max_per_artist,
        favorite_genre=favorite_genre,
        favorite_mood=favorite_mood,
        target_acousticness=acousticness,
        raw_request=request or "",
    )
    return normalize_plan(plan, songs)


# --- Gemini (hybrid) ---------------------------------------------------------
_warned_reasons: set = set()


def _warn_once(reason: str, message: str, *args) -> None:
    """Emit a WARNING only the first time per process for a given reason (keeps output clean)."""
    if reason not in _warned_reasons:
        _warned_reasons.add(reason)
        logger.warning(message, *args)


def _get_gemini_client():
    """Return a Gemini client, or None if unavailable. Never raises."""
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        return None  # offline by default -- no key, no warning, no network
    try:
        from google import genai  # lazy import: only when a key is present
    except ImportError:
        _warn_once("no_sdk", "Gemini key is set but 'google-genai' is not installed; running offline.")
        return None
    try:
        return genai.Client()
    except Exception as exc:  # noqa: BLE001 - any init failure => offline
        _warn_once("init_fail", "Could not initialize Gemini client (%s); running offline.",
                   type(exc).__name__)
        return None


def active_mode() -> str:
    return "hybrid (Gemini)" if _get_gemini_client() is not None else "offline"


def _plan_model() -> str:
    """Resolve the Gemini model name at call time (respects GEMINI_MODEL from .env)."""
    return os.getenv("GEMINI_MODEL", DEFAULT_PLAN_MODEL)


def llm_plan(request: str, songs: List[Dict], client) -> SessionPlan:
    """PLAN via Gemini structured output. Raises on failure so callers can fall back."""
    from pydantic import BaseModel  # bundled with google-genai

    genres = sorted({s["genre"] for s in songs})
    moods = sorted({s["mood"] for s in songs})

    # All fields required and simply-typed: Gemini's structured output rejects
    # Optional/nullable/defaulted fields with a 400. Use 0 for "unspecified minutes".
    class SessionPlanLLM(BaseModel):
        num_tracks: int
        target_minutes: float          # 0 => unspecified
        energy_trajectory: str
        start_energy: float
        end_energy: float
        min_distinct_genres: int
        max_per_artist: int
        favorite_genre: str
        favorite_mood: str
        target_acousticness: float

    prompt = (
        "You convert a listener's free-text playlist request into a structured session plan.\n"
        f"Available genres: {genres}\n"
        f"Available moods: {moods}\n\n"
        f'Request: "{request}"\n\n'
        "Rules:\n"
        "- energy_trajectory must be exactly one of: descending, ascending, steady.\n"
        "- 'wind down' => descending; 'build up' / 'ramp up' => ascending; otherwise steady.\n"
        "- start_energy/end_energy are 0..1. For descending, start > end; ascending, start < end.\n"
        "- If duration is given, set target_minutes and estimate num_tracks (~3.5 min/track).\n"
        "- 'no repeated artists' => max_per_artist = 1; otherwise a sensible small cap.\n"
        "- favorite_genre/favorite_mood must be chosen from the available lists.\n"
        "- min_distinct_genres from phrases like 'at least 3 genres' (default 1).\n"
        "- If no duration is given, set target_minutes to 0."
    )
    resp = client.models.generate_content(
        model=_plan_model(),
        contents=prompt,
        config={"response_mime_type": "application/json", "response_schema": SessionPlanLLM},
    )
    parsed = getattr(resp, "parsed", None)
    if parsed is None:
        raise ValueError("Gemini returned no parsed plan")

    minutes = float(parsed.target_minutes) if parsed.target_minutes and parsed.target_minutes > 0 else None
    plan = SessionPlan(
        num_tracks=int(parsed.num_tracks),
        target_minutes=minutes,
        energy_trajectory=str(parsed.energy_trajectory),
        start_energy=float(parsed.start_energy),
        end_energy=float(parsed.end_energy),
        min_distinct_genres=int(parsed.min_distinct_genres),
        max_per_artist=int(parsed.max_per_artist),
        favorite_genre=str(parsed.favorite_genre),
        favorite_mood=str(parsed.favorite_mood),
        target_acousticness=float(parsed.target_acousticness),
        raw_request=request or "",
    )
    return normalize_plan(plan, songs)


def llm_critique(plan: SessionPlan, playlist: List[PlaylistItem], client) -> List[Violation]:
    """Qualitative CHECK via Gemini. Returns actionable, track-targeted Violations.

    Each issue names a 1-based track and a fix directive so REPAIR can act on it.
    Raises on failure so callers can fall back to deterministic-only behavior.
    """
    from pydantic import BaseModel

    # All-required, simply-typed schema (avoids structured-output 400s).
    class CritiqueIssue(BaseModel):
        track_number: int          # 1-based; 0 => not track-specific
        problem: str
        fix: str                   # replace | change_mood | change_genre | none

    class Critique(BaseModel):
        overall_ok: bool
        issues: List[CritiqueIssue]

    tracklist = "\n".join(
        f"{i + 1}. {it.song['title']} - {it.song['artist']} "
        f"[{it.song['genre']}/{it.song['mood']}] energy={it.song['energy']:.2f}"
        for i, it in enumerate(playlist)
    )
    prompt = (
        "You are reviewing an auto-generated playlist against the listener's intent.\n"
        f'Original request: "{plan.raw_request}"\n'
        f"Intended energy trajectory: {plan.energy_trajectory} "
        f"({plan.start_energy:.2f} -> {plan.end_energy:.2f}).\n\n"
        f"Playlist:\n{tracklist}\n\n"
        "Identify tracks that clash with the requested vibe or flow. For each, give the\n"
        "1-based track_number and a fix directive:\n"
        "  - 'replace'      : swap this track for a better-fitting song\n"
        "  - 'change_mood'  : the mood clashes; pick a song with a different mood\n"
        "  - 'change_genre' : the genre clashes; pick a song with a different genre\n"
        "  - 'none'         : minor note only, no change needed\n"
        "If the playlist is good, set overall_ok=true and issues=[]. Be selective -- flag\n"
        "only genuine clashes, at most 3."
    )
    resp = client.models.generate_content(
        model=_plan_model(),
        contents=prompt,
        config={"response_mime_type": "application/json", "response_schema": Critique},
    )
    parsed = getattr(resp, "parsed", None)
    if parsed is None:
        raise ValueError("Gemini returned no critique")

    out: List[Violation] = []
    for issue in (parsed.issues or []):
        idx = int(issue.track_number) - 1
        track_index = idx if 0 <= idx < len(playlist) else None
        fix = issue.fix if issue.fix in ("replace", "change_mood", "change_genre") else None
        out.append(Violation("llm_critique", issue.problem, track_index=track_index, hint=fix))
    return out


def _auto_plan(request: str, songs: List[Dict]) -> SessionPlan:
    """Hybrid PLAN selector with graceful fallback to the deterministic parser."""
    client = _get_gemini_client()
    if client is not None:
        try:
            plan = llm_plan(request, songs, client)
            logger.info("PLAN via Gemini")
            return plan
        except Exception as exc:  # noqa: BLE001 - any failure => offline parser
            logger.warning("Gemini PLAN failed (%s: %s); falling back to rule-based parser.",
                           type(exc).__name__, exc)
    logger.info("PLAN via rule-based parser")
    return rule_based_plan(request, songs)


def _auto_critique(plan: SessionPlan, playlist: List[PlaylistItem]) -> List[Violation]:
    """Hybrid CHECK critique; returns [] offline or on any failure."""
    client = _get_gemini_client()
    if client is None:
        return []
    try:
        return llm_critique(plan, playlist, client)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Gemini CHECK failed (%s: %s); skipping qualitative critique.",
                       type(exc).__name__, exc)
        return []


def parse_request(request: str, songs: List[Dict], *,
                  planner: Optional[Callable[[str, List[Dict]], SessionPlan]] = None) -> SessionPlan:
    """PLAN entry point. `planner` is dependency-injected for tests (never hits network)."""
    plan_fn = planner or _auto_plan
    return plan_fn(request, songs)


# --- ACT: iterative build ----------------------------------------------------
def _ranked_candidates(prefs: Dict, pool: List[Dict], prev_song: Optional[Dict]
                       ) -> List[Tuple[Dict, float, List[str]]]:
    """Score every candidate against prefs, threading prev_song (activates tempo pacing)."""
    scored = [(s, *score_song(prefs, s, prev_song=prev_song)) for s in pool]
    scored.sort(
        key=lambda t: (t[1], recommender._tiebreak_score(prefs, t[0])),
        reverse=True,
    )
    return scored


def build_playlist(plan: SessionPlan, songs: List[Dict]) -> List[PlaylistItem]:
    """ACT: build the session one track at a time, steering energy + exclusions."""
    schedule = energy_schedule(plan)
    playlist: List[PlaylistItem] = []
    used_ids: set = set()
    artist_counts: Dict[str, int] = {}

    for i, target_e in enumerate(schedule):
        prefs = plan.user_prefs_at(target_e)
        excluded = {a for a, c in artist_counts.items() if c >= plan.max_per_artist}
        pool = [s for s in songs if s["id"] not in used_ids and s["artist"] not in excluded]
        if not pool:
            logger.warning("ACT: pool empty at track %d; relaxing artist cap.", i + 1)
            pool = [s for s in songs if s["id"] not in used_ids]
            if not pool:
                logger.warning("ACT: catalog exhausted at track %d; stopping early.", i + 1)
                break

        # Filter to an energy band around this track's target so the trajectory is
        # actually honored (energy is only 0.20 of score, so genre/mood would otherwise
        # flatten it). Widen to the whole pool only if the band is empty.
        band = [s for s in pool if abs(s["energy"] - target_e) <= plan.energy_tolerance]
        if not band:
            logger.warning("ACT: no song within energy tolerance at track %d; widening.", i + 1)
            band = pool

        if i == 0:
            song, score, explanation = recommend_songs(prefs, band, k=1)[0]  # no prev song
        else:
            prev = playlist[-1].song
            song, score, reasons = _ranked_candidates(prefs, band, prev)[0]  # <-- prev_song seam
            explanation = "; ".join(reasons)

        playlist.append(PlaylistItem(song, score, explanation, target_e))
        used_ids.add(song["id"])
        artist_counts[song["artist"]] = artist_counts.get(song["artist"], 0) + 1
        logger.info("ACT pick %d: %s by %s (score=%.3f, target_e=%.2f)",
                    i + 1, song["title"], song["artist"], score, target_e)

    return playlist


# --- CHECK: deterministic constraint validation ------------------------------
def critique(plan: SessionPlan, playlist: List[PlaylistItem]) -> List[Violation]:
    """Deterministic CHECK. Returns concrete violations; never raises."""
    violations: List[Violation] = []
    schedule = energy_schedule(plan)

    # Length
    if len(playlist) != plan.num_tracks:
        violations.append(Violation(
            "length", f"got {len(playlist)} tracks, wanted {plan.num_tracks}"))

    # Per-track energy proximity to schedule
    for i, item in enumerate(playlist):
        tgt = schedule[i] if i < len(schedule) else schedule[-1]
        if abs(item.song["energy"] - tgt) > plan.energy_tolerance:
            violations.append(Violation(
                "energy",
                f"track {i + 1} energy {item.song['energy']:.2f} vs target {tgt:.2f}",
                i))

    # Monotonic direction for asc/desc
    if plan.energy_trajectory in ("ascending", "descending") and len(playlist) >= 2:
        for i in range(1, len(playlist)):
            delta = playlist[i].song["energy"] - playlist[i - 1].song["energy"]
            if plan.energy_trajectory == "descending" and delta > plan.energy_tolerance:
                violations.append(Violation(
                    "trajectory", f"track {i + 1} rises against descending trend", i))
            if plan.energy_trajectory == "ascending" and delta < -plan.energy_tolerance:
                violations.append(Violation(
                    "trajectory", f"track {i + 1} drops against ascending trend", i))

    # Distinct genres (attach a redundant-genre track index so REPAIR can act)
    genre_counts = Counter(it.song["genre"] for it in playlist)
    if len(genre_counts) < plan.min_distinct_genres:
        redundant_idx = next(
            (i for i, it in enumerate(playlist) if genre_counts[it.song["genre"]] > 1), None)
        violations.append(Violation(
            "genres",
            f"{len(genre_counts)} distinct genres, wanted >= {plan.min_distinct_genres}",
            redundant_idx))

    # Artist cap (flag the first over-cap occurrence so REPAIR can swap it)
    seen: Dict[str, int] = {}
    for i, it in enumerate(playlist):
        a = it.song["artist"]
        seen[a] = seen.get(a, 0) + 1
        if seen[a] > plan.max_per_artist:
            violations.append(Violation(
                "artist",
                f"artist {a} appears {seen[a]} times (cap {plan.max_per_artist})",
                i))
            break

    return violations


# --- REPAIR: bounded swap loop -----------------------------------------------
_KIND_PRIORITY = {"artist": 0, "genres": 1, "trajectory": 2, "energy": 3}


def _worst(track_local: List[Violation]) -> Violation:
    return min(track_local, key=lambda v: _KIND_PRIORITY.get(v.kind, 4))


def repair(plan: SessionPlan, playlist: List[PlaylistItem], songs: List[Dict],
           max_iters: int = MAX_REPAIR_ITERS) -> Tuple[List[PlaylistItem], List[Violation]]:
    """REPAIR: swap offending tracks to satisfy violations, bounded by max_iters."""
    schedule = energy_schedule(plan)

    for iteration in range(max_iters):
        violations = critique(plan, playlist)
        track_local = [v for v in violations if v.track_index is not None]
        if not track_local:
            break

        v = _worst(track_local)
        i = v.track_index
        old = playlist[i].song
        tgt = schedule[i] if i < len(schedule) else schedule[-1]
        prefs = plan.user_prefs_at(tgt)
        prev = playlist[i - 1].song if i > 0 else None

        used = {it.song["id"] for j, it in enumerate(playlist) if j != i}
        counts: Dict[str, int] = {}
        for j, it in enumerate(playlist):
            if j != i:
                counts[it.song["artist"]] = counts.get(it.song["artist"], 0) + 1
        over_cap = {a for a, c in counts.items() if c >= plan.max_per_artist}
        pool = [s for s in songs if s["id"] not in used and s["artist"] not in over_cap]

        if v.kind == "genres":
            present = {it.song["genre"] for j, it in enumerate(playlist) if j != i}
            pool = [s for s in pool if s["genre"] not in present]
        elif v.kind in ("energy", "trajectory"):
            band = [s for s in pool if abs(s["energy"] - tgt) <= plan.energy_tolerance]
            pool = band or pool

        if not pool:
            break

        ranked = _ranked_candidates(prefs, pool, prev)

        # Choose a replacement that actually reduces the chosen violation.
        chosen = None
        if v.kind in ("energy", "trajectory"):
            for cand, score, reasons in ranked:
                if abs(cand["energy"] - tgt) < abs(old["energy"] - tgt):
                    chosen = (cand, score, reasons)
                    break
        else:  # artist / genres: any candidate from the restricted pool helps
            chosen = ranked[0]

        if chosen is None:
            break  # can't improve this track; stop and report honestly

        cand, score, reasons = chosen
        logger.info("REPAIR %d: swap track %d '%s' -> '%s' (%s)",
                    iteration + 1, i + 1, old["title"], cand["title"], v.kind)
        playlist[i] = PlaylistItem(cand, score, "; ".join(reasons), tgt)

    residual = critique(plan, playlist)
    if residual:
        logger.info("REPAIR done: %d residual violation(s) unresolved.", len(residual))
    else:
        logger.info("REPAIR done: all deterministic constraints satisfied.")
    return playlist, residual


# --- Gemini-directed REPAIR --------------------------------------------------
def apply_llm_fixes(plan: SessionPlan, playlist: List[PlaylistItem], songs: List[Dict],
                    issues: List[Violation]) -> List[PlaylistItem]:
    """Apply Gemini's track-targeted fixes by re-picking via the recommender.

    The LLM decides WHICH track and the direction; the recommender still chooses the
    actual replacement (no hallucinated songs). Swaps stay within the scheduled energy
    band so an LLM fix cannot fight the trajectory the deterministic pass just satisfied.
    """
    schedule = energy_schedule(plan)
    for v in issues:
        i = v.track_index
        if i is None or not (0 <= i < len(playlist)):
            continue
        old = playlist[i].song
        tgt = schedule[i] if i < len(schedule) else schedule[-1]
        prefs = plan.user_prefs_at(tgt)
        prev = playlist[i - 1].song if i > 0 else None

        # Exclude every currently-used song (incl. this slot) so we pick a fresh track.
        used = {it.song["id"] for it in playlist}
        counts: Dict[str, int] = {}
        for j, it in enumerate(playlist):
            if j != i:
                counts[it.song["artist"]] = counts.get(it.song["artist"], 0) + 1
        over_cap = {a for a, c in counts.items() if c >= plan.max_per_artist}
        pool = [s for s in songs if s["id"] not in used and s["artist"] not in over_cap]

        # Keep the fix within the scheduled energy band, then honor the direction.
        band = [s for s in pool if abs(s["energy"] - tgt) <= plan.energy_tolerance]
        pool = band or pool
        if v.hint == "change_genre":
            pool = [s for s in pool if s["genre"] != old["genre"]] or pool
        elif v.hint == "change_mood":
            pool = [s for s in pool if s["mood"] != old["mood"]] or pool

        if not pool:
            continue
        cand, score, reasons = _ranked_candidates(prefs, pool, prev)[0]
        if cand["id"] == old["id"]:
            continue
        logger.info("REPAIR (Gemini): track %d '%s' -> '%s' (%s)",
                    i + 1, old["title"], cand["title"], v.hint)
        playlist[i] = PlaylistItem(cand, score, "; ".join(reasons), tgt)
        v.detail = f"{v.detail} [fixed: swapped to {cand['title']}]"
    return playlist


# --- Orchestration -----------------------------------------------------------
def run_agent(request: str, csv_path: str = "data/songs.csv", *,
              planner: Optional[Callable[[str, List[Dict]], SessionPlan]] = None,
              critic: Optional[Callable[[SessionPlan, List[PlaylistItem]], List[Violation]]] = None,
              overrides: Optional[Dict] = None,
              verbose: bool = False) -> AgentResult:
    """Top-level PLAN -> ACT -> CHECK -> REPAIR loop with a safe top-k fallback."""
    setup_logging(verbose)
    songs = load_songs(csv_path)
    mode = active_mode()

    try:
        # PLAN
        plan = parse_request(request, songs, planner=planner)
        if overrides:
            if overrides.get("num_tracks"):
                plan.num_tracks = int(overrides["num_tracks"])
            elif overrides.get("target_minutes"):
                plan.target_minutes = float(overrides["target_minutes"])
                plan.num_tracks = 0  # force recompute from minutes
            plan = normalize_plan(plan, songs)
        logger.info("PLAN: %s", asdict(plan))

        # ACT
        playlist = build_playlist(plan, songs)

        # CHECK (deterministic) + REPAIR
        det = critique(plan, playlist)
        logger.info("CHECK: %d deterministic violation(s) before repair.", len(det))
        playlist, residual = repair(plan, playlist, songs)

        # CHECK (qualitative / Gemini) -> drives a further REPAIR pass.
        notes = critic(plan, playlist) if critic is not None else _auto_critique(plan, playlist)
        for n in notes:
            loc = f" [track {n.track_index + 1}, fix={n.hint}]" if n.track_index is not None else ""
            logger.info("CHECK (Gemini): %s%s", n.detail, loc)

        actionable = [n for n in notes if n.track_index is not None and n.hint]
        if actionable:
            logger.info("REPAIR (Gemini): applying %d LLM-directed fix(es).", len(actionable))
            playlist = apply_llm_fixes(plan, playlist, songs, actionable)
            playlist, residual = repair(plan, playlist, songs)  # protect hard constraints

        return AgentResult(plan=plan, playlist=playlist, violations=residual,
                           notes=notes, mode=mode, fell_back=False)

    except Exception as exc:  # noqa: BLE001 - guardrail: user always gets a playlist
        logger.warning("run_agent failed (%s); using safe top-k fallback.", exc)
        fallback_prefs = {
            "favorite_genre": "pop", "favorite_mood": "chill",
            "target_energy": 0.5, "target_acousticness": 0.5,
            "target_valence": 0.5, "target_danceability": 0.5,
        }
        try:
            recs = recommend_songs(fallback_prefs, songs, k=min(FALLBACK_K, len(songs)))
            playlist = [PlaylistItem(s, sc, ex, s["energy"]) for s, sc, ex in recs]
        except Exception:  # noqa: BLE001
            playlist = []
        return AgentResult(
            plan=None, playlist=playlist,
            violations=[Violation("fallback", "agent failed; returned plain top-k")],
            notes=[], mode=mode, fell_back=True)
