# 🎧 VibeMatch 2.0 — An Agentic Playlist Builder

**Turn a sentence into a validated playlist.** You describe a listening session in
plain English — *"a 40-minute focus session that gradually winds down, no repeated
artists, at least 3 genres"* — and an agent plans it, builds it track by track,
checks its own work against your constraints, and repairs what it got wrong. What
it still can't satisfy, it reports honestly instead of hiding.

```
Request ──► PLAN ──► ACT ──► CHECK ──► REPAIR ──► Validated playlist
                                └── human review / profile override ──┘
```

Two front ends (a Streamlit UI and a CLI), two runtimes (fully offline, or hybrid
with Google Gemini for the language-heavy steps), one unchanged scoring engine
underneath.

---

## The original project (Modules 1–3)

This project extends **VibeMatch 1.0**, my *Music Recommender Simulation* from
Modules 1–3. That version was a small, transparent, content-based recommender: it
represented each song by its attributes (genre, mood, energy, tempo, acousticness,
valence, danceability) and a listener as a compact taste profile, then scored every
song by weighted closeness to that profile and returned the top *k* ranked matches.
Its goals were interpretability over accuracy — every recommendation came with a
one-sentence explanation of *why* — and hands-on evaluation of what such a system
gets right and wrong (documented in [model_card.md](model_card.md) and the
experiments below).

**What Module 4 adds:** the scoring engine in [recommender.py](src/recommender.py) is
reused **completely untouched**. Everything new is a layer *around* it — an agentic
PLAN → ACT → CHECK → REPAIR loop, an LLM for free-text understanding and qualitative
critique, guardrails, a test suite, logging, and a UI. VibeMatch 1.0 answered *"which
songs fit this profile?"*. VibeMatch 2.0 answers *"build me a session that behaves
like this,"* and then verifies that it actually did.

### Why it matters

A ranked list is easy; a *sequenced* list that satisfies constraints is not. Real
products ("wind down for 40 minutes, don't repeat artists") need planning,
self-checking, and honest failure. This project is a small, fully inspectable version
of that problem — and of the safety question that comes with it: **how do you let an
LLM steer a system without letting it invent things?** Here, the LLM is allowed to
decide *what to aim for* and *what looks wrong*, but it is never allowed to name a
song. Every track that reaches the user came out of the deterministic recommender.

---

## Architecture Overview

Source diagram: **[diagrams/architecture.mmd](diagrams/architecture.mmd)** (Mermaid).

The system is five components plus two oversight layers:

| Component | Where | Job |
| --- | --- | --- |
| **Retriever / scorer** | [recommender.py](src/recommender.py) | The unchanged Module‑3 engine. Scores one song against a profile by weighted closeness (`mood .32 · genre .26 · energy .20 · acousticness .14 · tempo .08`) and ranks candidates. The catalog ([data/songs.csv](data/songs.csv), 100 songs / 17 genres / 28 moods) is the retrievable universe. |
| **Agent** | [agent.py](src/agent.py) | Orchestrates PLAN → ACT → CHECK → REPAIR. Never scores a song itself; it only steers the engine's inputs (`target_energy`, `prev_song`, artist/genre exclusions). |
| **Evaluator** | `critique()` + `llm_critique()` | Two independent checks: a deterministic constraint validator and an optional Gemini critique of *vibe/flow*. |
| **Repairer** | `repair()` + `apply_llm_fixes()` | Bounded self-correction — swaps offending tracks by re-querying the recommender. |
| **Interfaces** | [app.py](app.py), [agent_cli.py](src/agent_cli.py) | Streamlit UI and CLI. Both call the same `run_agent()`; the UI adds no recommendation logic. |
| **Human review** | UI sections 3–4, 6 | Energy-flow chart (scheduled vs. actual), unmet-constraint chips, AI critique notes, full run log — and a **profile editor** that lets a person overrule the AI's plan and rebuild. |
| **Automated testing** | [tests/](tests/), [experiments/](experiments/) | 15 pytest tests, all offline, plus adversarial-profile scripts. |

### Data flow

1. **Input** — free text arrives from the UI or the CLI.
2. **PLAN** — `parse_request()` converts it into a typed `SessionPlan` (track count,
   energy trajectory + endpoints, `min_distinct_genres`, `max_per_artist`, taste
   seeds, tolerance). Two interchangeable paths emit the *same* dataclass: Gemini
   structured output (`llm_plan`), or a deterministic keyword/regex parser
   (`rule_based_plan`). `normalize_plan()` then clamps every field into a satisfiable
   range, so a bad plan — from either path — can't reach the builder.
3. **ACT** — `energy_schedule()` turns the trajectory into a per-track energy target.
   For each slot the agent narrows the pool to an energy band around that target
   (energy is only 20% of the score, so genre/mood would otherwise flatten the arc),
   drops already-used songs and over-cap artists, and asks the recommender for its
   best pick. Tracks 2..n pass `prev_song`, activating the engine's tempo-pacing
   feature.
4. **CHECK** — the deterministic evaluator reports concrete `Violation`s (length,
   per-track energy, trajectory direction, distinct genres, artist cap), each carrying
   the **track index** that caused it. In hybrid mode Gemini then reviews the
   tracklist for qualitative clashes and returns a track number plus a fix
   *directive* (`replace` / `change_mood` / `change_genre`).
5. **REPAIR** — a bounded loop (max 8 iterations) fixes the highest-priority
   track-local violation by re-picking that slot from a restricted pool, then
   re-checks. Gemini-directed fixes run through the same mechanism, and a final
   deterministic pass runs afterwards so an LLM suggestion can never break a hard
   constraint it just satisfied.
6. **Output** — playlist + per-track explanation + **residual violations** + AI notes,
   with the whole trace written to `logs/agent.log` and mirrored in the UI.

### Where humans and tests check the AI

- **Inspection, not trust.** The UI plots *scheduled target vs. actual energy* so a
  person can see the arc the agent promised against the one it delivered, and shows
  every unmet constraint as a warning chip.
- **Human override.** The profile editor renders the plan the AI inferred as editable
  widgets. On rebuild, the hand-edited plan is injected as the PLAN step — the human
  becomes the planner. This is the correction path for the AI's most failure-prone
  step (free text → intent).
- **Mode control.** A toggle forces fully offline operation by injecting the
  rule-based planner and a no-op critic, so nothing leaves the machine even when a key
  is present.
- **Tests as the regression net.** The pytest suite unsets the API keys and injects
  planner/critic stubs, so it verifies the *agent's* logic without the network — that
  REPAIR terminates, that constraints hold, that an LLM directive actually causes a
  swap, and that infeasible requests degrade instead of crashing.

---

## Setup Instructions

**Requirements:** Python 3.10+ (developed on 3.14). No API key needed — the whole
system runs offline by default.

```bash
# 1. Clone and enter the project
git clone <your-repo-url>
cd ai110-module3show-musicrecommendersimulation-starter

# 2. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4a. Run the agent from the CLI (offline, no key required)
python -m src.agent_cli "a 40-minute focus session that gradually winds down, no repeated artists, at least 3 genres"

# 4b. Or launch the web UI  (run from the project root so data/ resolves)
streamlit run app.py

# 5. Run the tests
pytest -q
```

**Optional — enable hybrid AI mode.** Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-flash-latest   # optional override
```

With a key present, the PLAN and CHECK steps use Gemini automatically; without one
the agent stays deterministic. `.env` is gitignored. Other entry points:

```bash
python -m src.main                          # original Module-3 top-k recommender
python -m experiments.adversarial_profiles   # edge-case scoring experiments
python -m experiments.weight_shift_test      # weight-sensitivity experiment
python -m src.agent_cli "chill lofi study set" --tracks 6 --verbose
```

---

## Sample Interactions

All output below is **verbatim** from real runs (log lines included). Offline runs
are reproducible; Gemini runs vary slightly between calls.

### Example 1 — Offline, end-to-end: a 40-minute wind-down

**Command**

```bash
$ python -m src.agent_cli "a 40-minute focus session that gradually winds down, no repeated artists, at least 3 genres"
```

**Output** (log trace, then the playlist — abridged to 5 of 11 tracks for length)

```text
INFO agent PLAN via rule-based parser
INFO agent PLAN: {'num_tracks': 11, 'target_minutes': 40.0, 'energy_trajectory': 'descending',
     'start_energy': 0.75, 'end_energy': 0.28, 'min_distinct_genres': 3, 'max_per_artist': 1,
     'favorite_genre': 'pop', 'favorite_mood': 'focused', 'target_acousticness': 0.5,
     'energy_tolerance': 0.12, ...}
INFO agent ACT pick 1: City Of Glass by Pastel Riot (score=0.598, target_e=0.75)
INFO agent ACT pick 2: Second Wind by The Highlands (score=0.633, target_e=0.70)
INFO agent ACT pick 3: Slow Parade by Marigold Sky (score=0.633, target_e=0.66)
...
INFO agent ACT pick 11: Cedar & Smoke by Willow Creek (score=0.353, target_e=0.28)
INFO agent CHECK: 0 deterministic violation(s) before repair.
INFO agent REPAIR done: all deterministic constraints satisfied.

mode: offline

Plan: 11 tracks | trajectory=descending (0.75 -> 0.28) | genre~pop | mood~focused | >=3 genres | <=1/artist

Playlist:
   1. City Of Glass - Pastel Riot  [pop/moody] energy=0.71 score=0.60
      because: Different mood (moody, you like focused); Same genre you like (pop); Energy 0.71 is very close to your target 0.75; Acousticness 0.2 is near your target 0.5
   2. Second Wind - The Highlands  [pop/hopeful] energy=0.63 score=0.63
      because: ... Energy 0.63 is very close to your target 0.703; Tempo 110 bpm keeps pace with the previous song (108 bpm)
   6. Study Window - Dust & Static  [lofi/focused] energy=0.44 score=0.67
      because: Matches your mood (focused); Unrelated genre (lofi); Energy 0.44 is very close to your target 0.515; Tempo 82 bpm keeps pace with the previous song (112 bpm)
   9. Riddim Tide - Kingston Row  [reggae/relaxed] energy=0.48 score=0.39
      because: ... Energy 0.48 is very close to your target 0.374; Tempo 86 bpm keeps pace with the previous song (98 bpm)
  11. Cedar & Smoke - Willow Creek  [folk/wistful] energy=0.40 score=0.35
      because: ... Energy 0.4 is very close to your target 0.28; Acousticness 0.8 is near your target 0.5; Tempo 94 bpm keeps pace with the previous song (92 bpm)
```

**What this demonstrates:** `40-minute` → 11 tracks (÷3.5 min); `winds down` →
`descending`; `no repeated artists` → `max_per_artist=1`; `at least 3 genres` → `3`.
Energy falls 0.71 → 0.40 across the set, every track sits inside its energy band, all
11 artists are unique, 6 distinct genres — **zero violations, no repair needed.** Note
`Tempo … keeps pace with the previous song`: that's the `prev_song` seam, a feature of
the Module‑3 engine that nothing before this agent exercised.

### Example 2 — Offline, opposite trajectory: an ascending gym warm-up

**Command**

```bash
$ python -m src.agent_cli "6 songs that build up for an upbeat gym warm-up"
```

**Output**

```text
INFO agent PLAN via rule-based parser
INFO agent PLAN: {'num_tracks': 6, 'energy_trajectory': 'ascending', 'start_energy': 0.3,
     'end_energy': 0.85, 'min_distinct_genres': 1, 'max_per_artist': 6,
     'favorite_genre': 'pop', 'favorite_mood': 'upbeat', ...}
INFO agent ACT pick 1: Midnight Coding by LoRoom (score=0.311, target_e=0.30)
INFO agent ACT pick 2: Static Hearts by Violet Transit (score=0.517, target_e=0.41)
INFO agent ACT pick 3: Slow Parade by Marigold Sky (score=0.637, target_e=0.52)
INFO agent ACT pick 4: Second Wind by The Highlands (score=0.646, target_e=0.63)
INFO agent ACT pick 5: Electric Smile by Nova Bell (score=0.921, target_e=0.74)
INFO agent ACT pick 6: Sunrise City by Neon Echo (score=0.627, target_e=0.85)
INFO agent CHECK: 0 deterministic violation(s) before repair.
INFO agent REPAIR done: all deterministic constraints satisfied.

mode: offline

Plan: 6 tracks | trajectory=ascending (0.30 -> 0.85) | genre~pop | mood~upbeat | >=1 genres | <=6/artist

Playlist:
   1. Midnight Coding - LoRoom  [lofi/chill] energy=0.42 score=0.31
   2. Static Hearts - Violet Transit  [indie pop/melancholy] energy=0.52 score=0.52
   3. Slow Parade - Marigold Sky  [pop/nostalgic] energy=0.58 score=0.64
   4. Second Wind - The Highlands  [pop/hopeful] energy=0.63 score=0.65
   5. Electric Smile - Nova Bell  [pop/upbeat] energy=0.85 score=0.92
      because: Matches your mood (upbeat); Same genre you like (pop); Energy 0.85 is very close to your target 0.74; Tempo 122 bpm keeps pace with the previous song (110 bpm)
   6. Sunrise City - Neon Echo  [pop/happy] energy=0.82 score=0.63
```

**What this demonstrates:** the same pipeline, inverted. `build up` / `warm-up` →
`ascending`; energy climbs **0.42 → 0.52 → 0.58 → 0.63 → 0.85** (0.82 on the last slot —
the closest remaining track to a 0.85 target)
and BPM climbs with it (78 → 98 → 104 → 110 → 122 → 118). Track 1 scores only 0.31 —
the agent deliberately accepts a weak *taste* fit to honor the *structure* the user
asked for, which is exactly the trade-off a ranked top‑k list can't make.

### Example 3 — AI feature: Gemini PLAN + critique-driven REPAIR

Same request as Example 1, now with `GEMINI_API_KEY` set.

**Command**

```bash
$ python -m src.agent_cli "a 40-minute focus session that gradually winds down, no repeated artists, at least 3 genres"
```

**Output**

```text
INFO agent PLAN via Gemini
INFO agent PLAN: {'num_tracks': 11, 'target_minutes': 40.0, 'energy_trajectory': 'descending',
     'start_energy': 0.7, 'end_energy': 0.2, 'min_distinct_genres': 3, 'max_per_artist': 1,
     'favorite_genre': 'lofi', 'favorite_mood': 'focused', 'target_acousticness': 0.6, ...}
INFO agent ACT pick 4: Study Window by Dust & Static (score=0.949, target_e=0.55)
INFO agent ACT pick 5: Focus Flow by LoRoom (score=0.954, target_e=0.50)
INFO agent ACT pick 10: Glacier Drift by Aurora Field (score=0.499, target_e=0.25)
INFO agent ACT pick 11: Northern Hum by Still Waters (score=0.490, target_e=0.20)
INFO agent CHECK: 0 deterministic violation(s) before repair.
INFO agent REPAIR done: all deterministic constraints satisfied.
INFO agent CHECK (Gemini): Energy increases from 0.24 to 0.27 at the end of the playlist,
     interrupting the gradual wind-down toward 0.20. [track 11, fix=replace]
INFO agent REPAIR (Gemini): applying 1 LLM-directed fix(es).
INFO agent REPAIR (Gemini): track 11 'Northern Hum' -> 'Moonlit Sonata Redux' (replace)
INFO agent REPAIR done: all deterministic constraints satisfied.

mode: hybrid (Gemini)

Plan: 11 tracks | trajectory=descending (0.70 -> 0.20) | genre~lofi | mood~focused | >=3 genres | <=1/artist

Playlist:
   4. Study Window - Dust & Static  [lofi/focused] energy=0.44 score=0.95
   5. Focus Flow - LoRoom  [lofi/focused] energy=0.40 score=0.95
   9. Tidal Bloom - Orbit Bloom  [ambient/dreamy] energy=0.31 score=0.50
  10. Glacier Drift - Aurora Field  [ambient/serene] energy=0.24 score=0.50
  11. Moonlit Sonata Redux - Aria Vale  [classical/melancholy] energy=0.30 score=0.35

Gemini critique notes:
  - Energy increases from 0.24 to 0.27 at the end of the playlist, interrupting the gradual
    wind-down toward 0.20. [fixed: swapped to Moonlit Sonata Redux]
```

**What this demonstrates — and where the AI was wrong.** Two clear wins over the
rule-based parser: Gemini inferred `favorite_genre='lofi'` and
`target_acousticness=0.6` from *"focus session"* (the keyword parser found no genre in
the text and fell back to `pop`), and average track fit rose from 0.55 to 0.61 on the
identical request — five tracks score above 0.64, with two at 0.95. Its **CHECK** step then caught a real
end-of-playlist energy bump the deterministic checker had allowed, because a +0.03 rise
sits inside the 0.12 tolerance.

But the *fix* was worse than the problem: it replaced a 0.27-energy track with a
0.30-energy one, making the bump slightly larger, and dropped fit from 0.49 to 0.35.
The guardrail still held — the LLM named a *slot* and a *direction*, the recommender
chose the song, and the mandatory deterministic re-check confirmed all hard constraints
still passed. **This is the core design lesson: give the LLM judgment, not authority.**
A second run on a different request produced a fix that was straightforwardly good
(`"The romantic mood of Velvet Whisper does not fit an upbeat gym warm-up context"` →
`[track 2, fix=change_mood]` → swapped to a dreamy r&b track), so the critique is
useful on average, not reliably.

---

## Reliability & Guardrail Results

Six guardrails, and the evidence each one works.

### 1. Bounded self-correction — the iteration cap stops an infinite loop

The most valuable guardrail result in the project. This request is **genuinely
impossible**: 5 high-energy tracks (targets ~0.80) from 5 *distinct* genres, but the
catalog's high-energy songs cluster in pop/edm — so the genre constraint and the energy
constraint fight each other.

**Command**

```bash
$ python -m src.agent_cli "high energy party set, 5 songs, no repeated artists, at least 5 genres"
```

**Output**

```text
INFO agent CHECK: 1 deterministic violation(s) before repair.
INFO agent REPAIR 1: swap track 1 'Sunrise City' -> 'Sunlit Dub' (genres)
INFO agent REPAIR 2: swap track 2 'Electric Smile' -> 'Midnight Coding' (genres)
INFO agent REPAIR 3: swap track 3 'Paper Crowns' -> 'Spacewalk Thoughts' (genres)
INFO agent REPAIR 4: swap track 1 'Sunlit Dub' -> 'Sunrise City' (energy)      <-- oscillation starts
INFO agent REPAIR 5: swap track 1 'Sunrise City' -> 'Sunlit Dub' (genres)
INFO agent REPAIR 6: swap track 1 'Sunlit Dub' -> 'Sunrise City' (energy)
INFO agent REPAIR 7: swap track 1 'Sunrise City' -> 'Sunlit Dub' (genres)
INFO agent REPAIR 8: swap track 1 'Sunlit Dub' -> 'Sunrise City' (energy)
INFO agent REPAIR done: 3 residual violation(s) unresolved.

Could not fully satisfy:
  - [energy] track 2 energy 0.42 vs target 0.80
  - [energy] track 3 energy 0.28 vs target 0.80
  - [genres] 4 distinct genres, wanted >= 5
```

**Result:** the agent oscillates between two locally-correct choices and
`MAX_REPAIR_ITERS = 8` cuts it off. The user still gets a full 5-track playlist, plus
an exact statement of the three things that couldn't be satisfied. **A self-correcting
loop without a cap is an infinite loop**, and honest partial failure beats a silent
one.

### 2. Safe fallback — the user always gets a playlist

`run_agent` wraps the entire pipeline in a try/except. Simulating a crash in the PLAN
step:

```bash
$ python -c "
from src.agent import run_agent
def boom(req, songs): raise RuntimeError('simulated PLAN crash')
r = run_agent('chill lofi evening', planner=boom)
print('mode:', r.mode, '| fell_back:', r.fell_back)
print('violations:', [(v.kind, v.detail) for v in r.violations])
"
```

```text
WARNING agent run_agent failed (simulated PLAN crash); using safe top-k fallback.
mode: offline | fell_back: True
violations: [('fallback', 'agent failed; returned plain top-k')]
tracks returned: 8
  1. Sunlit Dub - Green Harbor [reggae/chill] score=0.70
  2. Midnight Coding - LoRoom [lofi/chill] score=0.67
  3. Rainy Tuesday - Cassette Bloom [lofi/chill] score=0.64
  ...
  8. Paper Crowns - Bright Avenue [pop/happy] score=0.57
```

**Result:** no traceback reaches the user. They get a plain top‑k list, `fell_back=True`
is flagged in both the CLI and the UI (⚠️ *"Safe fallback: this is a plain top-k list,
not an agent-planned session"*), and the cause is in the log.

### 3. Input clamping — absurd inputs are normalized, not crashed

`normalize_plan()` is the choke point every plan passes through, from *either* parser.
Asking for 999 tracks from a 100-song catalog:

```bash
$ python -m src.agent_cli "high energy party set, no repeated artists, at least 6 genres" --tracks 999
```

```text
INFO agent PLAN: {'num_tracks': 100, ...}     # 999 clamped to the catalog size
...
Could not fully satisfy:
  - [energy] track 66 energy 0.32 vs target 0.80
  ... (residual violations reported per track)
  - [artist] artist Neon Echo appears 2 times (cap 1)
```

It also clamps all energies/acousticness to `[0,1]`, tolerance to `[0.02, 0.5]`,
`min_distinct_genres` to `min(num_tracks, len(genres))`, swaps `start`/`end` energy
when they contradict the trajectory, and derives a track count from minutes when none
was given. **A hallucinated or nonsensical LLM plan cannot reach the builder.**

### 4. The LLM can never hallucinate a song

Structural, not probabilistic. `llm_critique` returns only a `track_number` and a fix
directive from a fixed enum (`replace` / `change_mood` / `change_genre` / `none`);
`apply_llm_fixes` then re-queries the *recommender* for the replacement, restricted to
the scheduled energy band. Every song the user sees came from `data/songs.csv` via
`score_song`. A directive for a track index that doesn't exist is dropped
(`track_index=None`), and a fix value outside the enum becomes `None` and is ignored.

### 5. Offline by default — no network on the default path

The Gemini SDK is imported **lazily**, only after a key is found. No key → no import,
no client, no request. Every failure mode degrades one step instead of erroring: no key
or no SDK → rule-based parser; Gemini PLAN raises → rule-based parser (logged as a
`WARNING`); Gemini CHECK raises → skip the qualitative critique. Warnings are
deduplicated per-process by `_warn_once` so a missing SDK doesn't spam the log. The UI's
Offline toggle goes further and *injects* the deterministic planner and a no-op critic,
so the app cannot reach the network even when a key is present.

### 6. Test suite — 15 tests, all offline

```bash
$ pytest -q
```

```text
...............                                                          [100%]
15 passed in 0.10s
```

An autouse fixture deletes `GEMINI_API_KEY` and `GOOGLE_API_KEY`, and the LLM seams are
dependency-injected, so the suite tests the agent's own logic with zero network calls.

| # | Test | Guarantee |
| --- | --- | --- |
| 1 | `test_rule_based_plan_parses_request` | trajectory / duration / artist cap parse correctly |
| 2 | `test_energy_schedule_descending_is_monotonic` | the schedule never violates its own direction |
| 3 | `test_prev_song_seam_activates_tempo` | tracks 2..n really receive `prev_song` (spy asserts non-`None`) |
| 4 | `test_no_repeated_artists` | `max_per_artist=1` yields all-unique artists |
| 5 | `test_critique_flags_energy_violation` | the evaluator flags the **correct track index** |
| 6 | `test_repair_terminates_and_returns_residual` | REPAIR always terminates and never raises |
| 7 | `test_no_key_runs_offline` | no key → `mode == "offline"`, full playlist, no fallback |
| 8 | `test_injected_planner_is_used` | the PLAN step is a swappable seam |
| 9 | `test_infeasible_constraints_degrade_gracefully` | impossible requests → playlist + honest report |
| 10 | `test_injected_critic_surfaces_notes` | qualitative notes surface as advisory |
| 11 | `test_llm_critic_drives_a_repair` | an actionable directive **actually changes** the playlist |
| 12–15 | `tests/test_recommender.py` | the Module‑3 engine still sorts, respects `k`, and explains itself |

Test 11 is the one I'd point at in a code review: it runs the same plan twice, with and
without an actionable critic, and asserts the track at the flagged index differs — the
AI→repair wiring is verified end to end, without the network.

---

## Design Decisions

**Don't touch the engine.** [recommender.py](src/recommender.py) is unchanged from
Module 3. The agent steers it via `target_energy`, `prev_song`, and pool filtering.
*Trade-off:* the agent can't express anything the scoring rule doesn't support (it
can't say "prefer instrumentals"), and it needs the energy-band hack below to make the
trajectory stick. *Why anyway:* the engine stays independently testable, and every
score in the UI is directly traceable to Module‑3 logic I can explain line by line.

**Hybrid, offline-first — not LLM-first.** Every LLM step has a deterministic
counterpart that produces the same type. *Trade-off:* two PLAN implementations to keep
in sync. *Why anyway:* the project must run, and be graded, with no key and no network;
the LLM is an enhancement, never a dependency. It also makes the LLM's contribution
*measurable* — Example 3 is a controlled A/B of the same request through both parsers.

**The LLM plans and critiques; it never selects.** Discussed above. *Trade-off:* the
LLM can't say *"replace track 4 with Library Rain"* even when that's the right answer.
*Why anyway:* it makes hallucinated tracks structurally impossible rather than
unlikely.

**An energy band on top of the score.** Energy is only 20% of the score, so ranking
alone flattened the trajectory — the "wind-down" playlist barely wound down. ACT now
pre-filters candidates to `|energy − target| ≤ tolerance`. *Trade-off:* a hard filter
can exclude an otherwise perfect track, which is why track 1 of Example 2 scores 0.31.
*Why anyway:* if the user asks for structure, structure has to win; the band widens
automatically when it would otherwise be empty.

**Violations carry a track index.** The evaluator returns *where* the problem is, not
just that there is one, which is the only reason REPAIR can be a targeted swap instead
of a full rebuild. Global violations (`length`) deliberately carry `track_index=None`
and are reported rather than repaired.

**Report residual violations instead of hiding them.** *Trade-off:* the output
sometimes admits failure. *Why anyway:* "4 distinct genres, wanted ≥ 5" is more useful
than a confident-looking playlist that quietly ignored a constraint — and it's what
makes the tight-constraint case above legible instead of mysterious.

**Duration ≈ 3.5 min/track.** The CSV has no length column. *Trade-off:* estimated
durations. *Why anyway:* it lets duration-based requests work at all; the assumption is
a named constant (`AVG_TRACK_MIN`) and surfaced in the UI tooltip rather than buried.

**A UI with no logic in it.** [app.py](app.py) only calls `run_agent` and renders. Its
one real feature is oversight: the human can overrule the AI's plan and rebuild.
*Trade-off:* no UI-only conveniences. *Why anyway:* one code path means the UI can't
disagree with the CLI or the tests.

---

## Testing Summary

**What worked.** Both parsers hit the same `SessionPlan` contract, so the pipeline is
genuinely parser-agnostic — which is what let me swap in stubs and test the agent
without the network. The deterministic evaluator/repairer pair does the real work:
clean requests (Examples 1 and 2) come out with **zero violations**, and REPAIR fixes
the fixable ones (three genre swaps in the tight-constraint case). The `prev_song` seam
activated a Module‑3 feature nothing had exercised — audible as monotonic BPM in
Example 2. Guardrails held under everything I threw at them: 999 tracks, an impossible
5-genre/5-track request, a simulated crash, deleted API keys.

**What didn't.** Three real failures, kept rather than papered over:

1. **REPAIR oscillates on contradictory constraints.** Swapping to satisfy `genres`
   breaks `energy`, and back. The iteration cap contains it, but the loop has no memory
   of states it has already tried — a proper fix would be a visited-set or a combined
   cost function instead of a `_KIND_PRIORITY` ordering.
2. **The LLM's critique was right and its fix was wrong.** Example 3: it correctly
   spotted an energy bump the deterministic checker's 0.12 tolerance allowed, then
   "fixed" it with a track that made the bump *worse* and cut fit from 0.49 to 0.35.
   The AI's judgment was better than the rule; its action was worse. Nothing broke,
   because the LLM has no selection authority — but a swap that doesn't measurably
   improve the metric it cited shouldn't be accepted.
3. **The keyword parser has no world knowledge.** *"focus session"* gave it no genre,
   so `normalize_plan` defaulted to `pop` — the wrong seed for a study playlist. Gemini
   read the same three words as `lofi`/`acousticness=0.6` and returned a better playlist
   (avg fit 0.61 vs 0.55, with two tracks at 0.95). Keywords parse *syntax*; the LLM
   parses *intent*.

I also hit two bugs worth recording. Gemini's structured output returned HTTP 400 on
any `Optional`/defaulted field, which is why `SessionPlanLLM` is all-required and uses
`0` as the "unspecified minutes" sentinel. And in Streamlit, widget state can't be
written after its widget has rendered, so the profile editor queues the new plan in
`pending_profile` and seeds the widgets on the *next* rerun.

**What I learned.** *Verification is the hard part, not generation.* Getting a playlist
was quick; proving it matched the request required a typed plan, an evaluator that
knows which track is guilty, and a repair loop with a budget. The pattern that made
everything else possible was **dependency injection at the LLM seams** — `planner=` and
`critic=` are how the tests, the offline toggle, and the human profile editor all work.
The same seam serves testing, safety, and human oversight, and that stopped feeling
like a coincidence: they're the same requirement, which is *be able to replace the
model's judgment with something you control.*

---

## Limitations and Risks

The [model card](model_card.md) goes deeper; the main ones:

- **Small, uneven catalog (100 songs).** Energy clusters at the extremes and moods have
  a long tail, so multi-constraint requests run out of candidates — the direct cause of
  the oscillation in guardrail 1.
- **Content-based only, no discovery.** No collaborative filtering, so it can only
  recommend more of what you already like. At scale this is a filter bubble.
- **Weights can hide a bad match.** A song can win on mood + genre + energy while badly
  violating a low-weight feature like acousticness (see the "acoustic metal" experiment
  below).
- **Exact-match mood.** `chill` and `relaxed` score zero against each other on the
  highest-weighted feature (32%).
- **Estimated durations.** No track-length data; a "40-minute" playlist is 40 minutes
  ± reality.
- **The LLM is not evaluated systematically.** Its plans and critiques are inspected
  by hand, not scored against a labelled set — so Example 3's bad fix is an anecdote,
  not a measured error rate. That's the first thing I'd build next.
- **Labels are trusted blindly.** Wrong or biased genre/mood/feature values in the CSV
  propagate straight into recommendations.

---

## Appendix: Module‑3 evaluation experiments

The original scoring-rule experiments still run and still pass; they're what the
model card's bias analysis is built on.

```bash
python -m experiments.adversarial_profiles   # 4 edge-case profiles
python -m experiments.weight_shift_test      # 2x energy, 0.5x genre
```

**Adversarial profiles (abridged).** `metal + aggressive + energy 0.95 +
acousticness 0.95` (an impossible combination) returns:

```text
Iron Veins              0.85  metal/aggressive  energy=0.98 acoustic=0.02
Storm Runner            0.37  rock/intense      energy=0.91 acoustic=0.10
Dusty Backroads         0.24  country/nostalgic energy=0.55 acoustic=0.68
```

Iron Veins wins at 0.85 while being the *exact opposite* of the requested
acousticness — because that feature carries only 0.14 weight, one strongly-violated
low-weight feature can't override three satisfied high-weight ones. Other profiles
confirmed graceful degradation: an invalid genre *and* mood (`polka`/`triumphant`)
falls back to numeric closeness with honestly low scores (~0.35), and out-of-range
inputs (`energy=2.0`, `acousticness=-1.0`) are floored by the `max(0.0, …)` clamp
rather than producing negative scores. **No profile crashed the recommender.**

**Weight-shift test.** Doubling energy (0.20 → 0.40) and halving genre (0.26 → 0.13)
left the top‑5 order **unchanged** — only the scores moved, and all stayed in `[0,1]`
because `score_song` divides by the sum of active weights. Surprisingly the
genre-*neighbour* songs went **up** (Spacewalk Thoughts 0.82 → 0.88), since their
proximity to the energy target more than offset the halved genre credit. A weight shift
only reorders results when it changes who wins a genuine trade-off; when the leaders
satisfy both features at once, the ranking is robust.

---

## Project Structure

```
├── app.py                      # Streamlit UI (mode toggle, profile editor, logs)
├── src/
│   ├── agent.py                # PLAN -> ACT -> CHECK -> REPAIR + Gemini paths + guardrails
│   ├── agent_cli.py            # CLI entry point for the agent
│   ├── recommender.py          # Module-3 scoring engine (UNCHANGED)
│   └── main.py                 # Module-3 top-k demo
├── tests/                      # 15 offline tests (agent + recommender)
├── experiments/                # adversarial profiles, weight-shift sensitivity
├── data/songs.csv              # 100 songs / 17 genres / 28 moods
├── diagrams/architecture.mmd   # system diagram (Mermaid source)
├── logs/agent.log              # runtime trace (gitignored)
├── model_card.md               # intended use, bias, evaluation, responsible-AI reflection
├── PLAN.md                     # design notes for the Module-4 build
└── requirements.txt
```

---

## Reflection

This project taught me that the hard part of building with AI is not getting a model to
produce something — it's *bounding* what it's allowed to produce. My first instinct was
to let the LLM pick songs; the version I shipped lets it pick a *slot* and a
*direction* and hands selection back to code I can test. That single constraint is what
makes hallucinated tracks impossible instead of merely unlikely, and Example 3 is the
proof it was the right call: the model's critique was sharper than my rule, its fix was
worse than the problem, and because it had judgment but not authority, the bad fix cost
0.14 of fit instead of corrupting the output.

The problem-solving lesson generalizes past AI. Every hard piece of this system came
down to the same move: **make the uncertain part replaceable.** A typed `SessionPlan`
that both parsers must emit, `planner=`/`critic=` injection seams, an evaluator that
names the guilty track, a repair loop with a budget. Once the uncertain steps were
swappable, testing offline, a human override in the UI, and safe degradation stopped
being three separate features and became one property of the design. And the failure
I'm proudest of keeping is the honest one — *"4 distinct genres, wanted ≥ 5"* — because
learning to make a system admit what it couldn't do taught me more than any of the runs
where everything worked.

> The graded responsible-AI reflection — how I collaborated with AI, one helpful and one
> flawed AI suggestion, and the system's limitations — lives in
> **[model_card.md](model_card.md)**.
