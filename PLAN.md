# Project Plan — Extending the Music Recommender into an Applied AI System

This document records the plan for evolving **VibeMatch** from a rule-based prototype
into a full applied AI system. It captures (A) the four AI-feature options originally
proposed, (B) the option chosen, and (C) the approved implementation plan that was built.

---

## A. AI-feature options originally proposed

The starting point was a small, fully **rule-based** content recommender
(`score_song()` / `recommend_songs()` in `src/recommender.py`): a weighted-sum closeness
score over numeric attributes, a hand-coded `GENRE_NEIGHBORS` map, and template-built
explanations — **no LLM, no logging, no guardrails**. Four concrete ways to add a real,
fully-integrated AI feature were proposed:

1. **RAG — retrieval-grounded similarity + validated explanations.** Build a knowledge
   corpus (genre/mood docs) + a local TF-IDF index; retrieval *replaces* the hand-coded
   `GENRE_NEIGHBORS` map and grounds explanations in retrieved facts, with a validator
   rejecting any explanation citing facts not in the retrieved context.

2. **Agentic Workflow — session planner (plan → act → check → repair).** ⭐ *chosen.*
   Turn a free-text request into a validated, self-corrected playlist by calling the
   existing recommender as a tool iteratively, checking the assembled playlist against
   constraints, and repairing violations. Finally exercises the dormant `prev_song`
   tempo-pacing feature.

3. **Specialized model — bias detection + evaluation metrics.** Quantitative
   coverage/diversity/novelty/fairness metrics + a pretrained zero-shot classifier to
   enrich songs with inferred mood/theme labels, plus a fairness-aware re-ranker. Weakest
   fit (no true fine-tuning at this scale; heavy `transformers`/`torch` download).

4. **Reliability / testing — confidence scoring + self-critique loop.** Calibrated
   confidence per recommendation, a critic that withholds/replaces weak picks and can
   abstain, plus metamorphic/property tests and a reliability score.

**Decision:** Option **2 (Agentic Workflow)**, run in **hybrid** mode (offline by
default, **Google Gemini** when a key is present), with the catalog expanded to **100
songs**. The self-critique CHECK step is LLM-assisted (PLAN + CHECK use Gemini).

---

## B. Context for the chosen approach

**What it does:** turn a free-text request — e.g. *"a 40-minute focus session that
gradually winds down, no repeated artists, at least 3 genres"* — into a **validated,
self-corrected playlist** via a **PLAN → ACT → CHECK → REPAIR** loop. This changes the
system from a one-shot top-k into multi-step reasoning that builds, checks, and repairs
its own output — and it finally exercises the dormant `prev_song` tempo-pacing feature.

**Where the AI lives:**
- **PLAN** — Gemini parses free text into a structured `SessionPlan` (real NL
  understanding). Offline fallback: deterministic keyword parser.
- **CHECK** — deterministic constraint validation **+ a Gemini qualitative critique**.
  Offline fallback: deterministic checks only.
- **ACT/scoring stays the existing rule-based engine** — the agent only *orchestrates*
  `recommender.py`; it never rewrites scoring.

**Design principle:** `recommender.py` and `main.py` are **not modified**. The agent is a
thin orchestration layer that *calls* the existing functional core, steering its inputs
(`target_energy`, `prev_song`, artist exclusions) between calls.

---

## C. Approved implementation plan

### Dataset expansion — `data/songs.csv` → 100 songs
Expand 20 → **100 rows**, keeping the exact schema
(`id,title,artist,genre,mood,energy,tempo_bpm,valence,danceability,acousticness`) so
`load_songs()` and all scoring work unchanged. New rows spread evenly across genres/moods,
fill the old **0.55–0.72 energy gap**, and provide enough distinct artists that
`max_per_artist=1` and multi-genre sessions are feasible.

### Files
- `data/songs.csv` — expand to 100 songs (same fields).
- `src/agent.py` — `SessionPlan`, both parsers, PLAN/ACT/CHECK/REPAIR, hybrid Gemini,
  logging, guardrails.
- `src/agent_cli.py` — argparse entry, `python -m src.agent_cli "<request>"`, offline by default.
- `src/__init__.py`, `tests/__init__.py` — make real packages.
- `tests/test_agent.py` — deterministic + injected-planner tests (never hit the network).
- `requirements.txt` — add `google-genai`, keep `pytest`, drop unused `pandas` (and
  `streamlit` for now — it returns in the Streamlit UI phase), optional `python-dotenv`.
- `.gitignore` — add `logs/` and `.env`.
- `diagrams/architecture.mmd` — fill in the PLAN→ACT→CHECK→REPAIR flow.
- `README.md` / `model_card.md` — updated **last** (see Sequencing).

### `SessionPlan` schema (single source of truth for both parser paths)
`num_tracks`, `target_minutes`, `energy_trajectory` (descending|ascending|steady),
`start_energy`, `end_energy`, `min_distinct_genres`, `max_per_artist` (1 => no repeated
artists), `favorite_genre`, `favorite_mood`, `target_acousticness`, `energy_tolerance`,
`raw_request`. Both parsers end in a shared `normalize_plan()` that clamps energies to
`[0,1]`, resolves `num_tracks` from minutes (`AVG_TRACK_MIN = 3.5`), and clamps
`num_tracks <= len(catalog)`.

### The recommender seam (reuse, do NOT rewrite scoring)
- **Track 1:** `recommend_songs(prefs, band, k=1)[0]`.
- **Tracks 2..n:** score candidates with `score_song(prefs, s, prev_song=prev)` and rank
  by `(score, recommender._tiebreak_score(...))` — this threads the previous pick,
  activating tempo pacing. ACT filters candidates to an **energy band** around each
  track's target so the trajectory is actually honored (energy is only 0.20 of the score).

### Hybrid Gemini integration (PLAN + CHECK)
- SDK: `google-genai` (`from google import genai`); `genai.Client()` reads
  `GEMINI_API_KEY`/`GOOGLE_API_KEY`. Model `gemini-2.5-flash`.
- **PLAN (`llm_plan`)** and **CHECK critique (`llm_critique`)** use structured output
  (Pydantic `response_schema`); results are normalized/clamped.
- **Four fallback nets, all converging on the deterministic path** (never crash): no key,
  SDK ImportError, API failure, unexpected error. Offline is always the floor.
- Both Gemini paths are **dependency-injected** so tests use stubs and never hit the network.

### ACT / CHECK / REPAIR
- **ACT** — iterate the energy schedule; per track exclude used ids + at-cap artists,
  filter to the energy band, pick best-scoring match; relax the cap only if a step's pool
  empties (logged).
- **CHECK (`critique`)** — length, per-track energy, monotonic trajectory, distinct-genre
  floor, artist cap; track-local violations carry a `track_index`. Then optional Gemini
  qualitative notes.
- **REPAIR** — bounded swap loop (`MAX_REPAIR_ITERS = 8`): fix the worst track-local
  violation, re-check; report residual violations honestly on exhaustion.

### Logging & guardrails
- Stdlib `logging` → console (INFO) + `logs/agent.log` (DEBUG): plans, tool calls, checks,
  repairs, and every LLM fallback reason (never the API key or raw responses).
- Guardrails: iteration cap, input clamping, lazy SDK import (no network on the default
  path), and a top-level `run_agent` fallback to a plain top-k so the user always gets a
  playlist.

### CLI
`python -m src.agent_cli "<request>" [--tracks N] [--minutes M] [--csv PATH] [--verbose]`,
offline by default, with a mode banner ("offline" / "hybrid (Gemini)").

### Sequencing (this plan = core agent only)
1. **Core agentic feature + 100-song catalog** (this plan).
2. **Streamlit UI** (follow-on phase) — a `streamlit` front-end over `run_agent`;
   `streamlit` is re-added to `requirements.txt` then.
3. **Documentation last** — `README.md` and `model_card.md` updated only after the agent
   and the UI both exist, so everything is documented in a single pass.

### Verification
- Fresh venv: `pip install -r requirements.txt`, then `python -m src.agent_cli "..."` runs
  clean **offline** and writes `logs/agent.log`.
- With `GEMINI_API_KEY` set: banner shows "hybrid (Gemini)"; PLAN is Gemini-parsed and
  CHECK includes Gemini's critique.
- `pytest` passes: the original `test_recommender.py` tests (unchanged, now over 100 songs)
  plus `test_agent.py` — including a spy proving `score_song` receives a non-None
  `prev_song` for tracks 2..n, artist-cap/energy/REPAIR-termination cases, and the no-key
  offline path (all offline, no network).
- `python -m src.main` still produces its demo output over the expanded catalog.

---

## Status

Section **C (core agentic feature + 100-song catalog)** is **implemented and verified**
(14/14 tests pass). The **Streamlit UI** and the **documentation pass** are the remaining
follow-on phases.
