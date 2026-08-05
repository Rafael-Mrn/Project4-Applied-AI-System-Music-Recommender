# 🎧 Model Card: VibeMatch 2.0 — Agentic Playlist Builder

| | |
| --- | --- |
| **Name** | **VibeMatch 2.0** (extends VibeMatch 1.0, the Module 1–3 *Music Recommender Simulation*) |
| **Type** | Hybrid system: a deterministic content-based recommender + an LLM-assisted planning/critique agent |
| **Models used** | No trained model of my own. Scoring is a hand-written weighted-closeness rule. Google **Gemini** (`gemini-flash-latest`, configurable) is used *optionally* for two steps: free-text → structured plan, and a qualitative playlist critique. |
| **Runtime** | **Offline and deterministic by default.** Gemini activates only when `GEMINI_API_KEY` is set and `google-genai` is installed. |
| **Inputs / Outputs** | In: one free-text session request. Out: an ordered playlist with a per-track explanation, a list of constraints it could **not** satisfy, and optional AI critique notes. |
| **Catalog** | `data/songs.csv` — 100 songs, 17 genres, 28 moods, 67 artists |
| **Status** | Classroom project. Not deployed, not for real users. See [README.md](README.md) for architecture and run evidence. |

---

## 1. Intended Use

VibeMatch 2.0 turns a described listening *session* into a sequenced playlist. A user
writes something like *"a 40-minute focus session that gradually winds down, no repeated
artists, at least 3 genres"* and the agent plans it, builds it track by track, checks its
own output against those constraints, repairs what it can, and reports what it can't.

**In scope:** single-listener sessions over a small local CSV catalog; interpretable
recommendations where every pick can be explained in one sentence; demonstrating an
agentic PLAN → ACT → CHECK → REPAIR loop with guardrails and human oversight.

**Out of scope — do not use this for:** real product recommendations, anything involving
real user data, any claim of personalization learned from behavior (it learns nothing —
there is no training and no user history), or any setting where a person would be
affected by the output. It has no collaborative filtering, no audio analysis, no lyrics,
and a 100-song catalog.

**Change from VibeMatch 1.0.** 1.0 answered *"which songs fit this profile?"* and
returned a ranked top‑k. 2.0 answers *"build me a session that behaves like this,"* then
verifies that it did. The Module‑3 scoring engine (`src/recommender.py`) is reused
**completely unchanged**; everything new sits around it.

---

## 2. How the System Works

**The scorer (unchanged from 1.0).** Every song has a genre, a mood, an energy level, a
tempo, and an acousticness value (plus valence and danceability as tie-breakers). The
listener's taste is a set of targets. Each feature becomes a closeness value in `[0,1]`
— for numbers, `1 − |song − target|`, so *closer is better*; for genre, an exact match
scores full credit and a near neighbour (pop ≈ indie pop) gets partial credit through a
small **genre map**; mood is exact-match only. Those are combined in a weighted sum:

```
Score = 0.32·mood + 0.26·genre + 0.20·energy + 0.14·acousticness + 0.08·tempo
```

Tempo is measured against the **previous** song, so a sequence keeps a steady pace.

**The agent (new in 2.0).**

1. **PLAN** — the request becomes a typed `SessionPlan`: track count, energy trajectory
   (`ascending`/`descending`/`steady`) with start and end values, minimum distinct
   genres, max songs per artist, taste seeds, and an energy tolerance. Two interchangeable
   paths produce that same object: Gemini structured output, or a deterministic
   keyword/regex parser. `normalize_plan()` then clamps every field into a satisfiable
   range, so no plan — human, rule-based, or model-generated — reaches the builder in a
   broken state.
2. **ACT** — the trajectory becomes a per-track energy target. For each slot the agent
   narrows the candidate pool to an energy band around that target, drops already-used
   songs and over-cap artists, and asks the *recommender* for its best pick.
3. **CHECK** — a deterministic validator reports concrete violations (length, per-track
   energy, trajectory direction, distinct genres, artist cap), each tagged with the
   offending track index. In hybrid mode Gemini additionally reviews the tracklist for
   qualitative clashes and returns a track number plus a fix directive from a fixed enum.
4. **REPAIR** — a loop capped at 8 iterations re-picks offending slots from a restricted
   pool and re-checks. Gemini-directed fixes go through the same machinery, followed by a
   mandatory deterministic re-check.

**The one rule that shapes the whole design: the LLM may plan and criticize, but it may
never select a song.** It names a *slot* and a *direction*; the recommender chooses the
track. Every song a user sees came out of `data/songs.csv` via `score_song`.

---

## 3. Data

`data/songs.csv` — 100 songs, 17 genres, 28 moods, 67 artists. I authored it (the
starter had 10 songs; 1.0 had 20). Fields: `id, title, artist, genre, mood, energy,
tempo_bpm, valence, danceability, acousticness`.

Distribution as measured, not as intended:

| | |
| --- | --- |
| Energy | min 0.24, median 0.60, max 0.98 |
| Energy by band | 0.2–0.3: **3** · 0.3–0.4: 11 · 0.4–0.5: 17 · 0.5–0.6: 17 · 0.6–0.7: 20 · 0.7–0.8: 14 · 0.8–0.9: 11 · 0.9–1.0: **7** |
| Genres | 17, none a singleton (lofi 8, pop 7, rock/jazz/synthwave/indie pop 6 each) |
| Moods | 28, of which **7 appear exactly once** (`upbeat`, `uplifting`, `dark`, `tense`, `calm`, `triumphant`, `groovy`) |
| Artists | 67; the most frequent artist appears 3 times |

Growing from 20 to 100 songs **fixed** 1.0's headline data problem: the old catalog had a
hard gap between energy 0.55 and 0.72, so a "moderate energy" listener matched nothing.
That band now holds 37 songs. What it did *not* fix is the tails and the mood tail — see
below.

Still absent: lyrics, language, release year, popularity, track length, region, and any
data about what real people listen to. Titles, artists, and genre vocabulary are
invented and skew Western/anglophone.

---

## 4. Strengths

- **Constraint satisfaction, not just ranking.** On clean requests the agent hits every
  constraint: the 40-minute wind-down produced 11 tracks, energy falling 0.71 → 0.40, 11
  unique artists, 6 distinct genres, **zero violations**. A top‑k list cannot do this.
- **Honest failure.** When a request is impossible it still returns a playlist *and*
  states exactly what failed (`"4 distinct genres, wanted >= 5"`).
- **Fully explainable.** Every track carries a plain-language reason generated from the
  actual sub-scores, so a wrong pick is diagnosable rather than mysterious.
- **Graceful degradation everywhere.** No key → deterministic parser. Gemini errors →
  deterministic parser. Internal crash → safe top‑k fallback. Absurd input → clamped.
  The user always gets output; the log always says which path ran.
- **Testable despite the LLM.** 15 tests pass in ~0.1s with the API keys deleted, because
  the LLM steps are dependency-injected seams.
- **Human override.** The UI exposes the plan the AI inferred as editable fields; a
  rebuild pins the human's version as the PLAN step.

---

## 5. Limitations and Biases

### 5.1 Data biases

**The energy tails are nearly empty, and they are genre-locked.** Only **3** songs sit
below 0.30 energy and **6** at or below 0.32 — and every one of those six is `ambient` or
`classical`. So any request to genuinely wind *down* is forced into two genres regardless
of the listener's taste. This is visible in the hybrid run in the README: Gemini planned
`end_energy=0.20`, and the closest the catalog could offer was 0.24 and 0.30. The mirror
image exists at the top: the 21 songs above 0.78 energy are 10 of 17 genres, dominated by
`edm` (5) and `metal` (5). **Energy and genre are correlated in my data, so an energy
constraint silently becomes a genre constraint** — which is the underlying reason the
"5 high-energy songs from 5 distinct genres" request could not be satisfied.

**Exact-match mood punishes rare moods.** Mood is the heaviest feature at 32% of the
score, and it is compared by exact string match — `chill` and `relaxed` score zero
against each other. Seven moods appear on exactly one song, so a listener who asks for
`triumphant` or `groovy` can earn full mood credit from a single track and then takes a
32% penalty on every other slot. Mainstream-labelled moods (`moody` 9, `nostalgic` 8,
`playful` 7) are structurally advantaged. 1.0 had this flaw and 2.0 still does; the
genre map was never given a mood equivalent.

**A low-weight feature can be ignored entirely.** With `acousticness` at 0.14, a song can
win on mood + genre + energy while being the exact opposite of what was asked. The
adversarial experiment is unambiguous: for `metal + aggressive + energy 0.95 +
acousticness 0.95`, *Iron Veins* scores **0.85** with `acousticness=0.02`. Three
satisfied heavy features drown one badly-violated light one.

**Invented, Western-skewed catalog.** Genre and mood vocabularies, artist names, and
feature values are all mine. Any bias in my labelling propagates directly into
recommendations, and the system trusts those labels absolutely — there is no audio to
check them against.

### 5.2 Biases the agent layer *adds*

**The energy band converts data gaps into hard failures.** ACT filters candidates to
`|energy − target| ≤ 0.12` before scoring, because energy is only 20% of the score and
ranking alone flattened the trajectory. The side effect: where the catalog is thin, the
band is empty, so the agent widens it and then flags a violation. Sparse regions of the
data don't degrade gently here — they fail loudly.

**The LLM injects cultural priors as "taste."** Given *"focus session"*, Gemini set
`favorite_genre='lofi'` and `acousticness=0.6`. That is a *better* playlist than the
keyword parser's `pop` default — and it is also an unexamined assumption that focus music
is lofi, which is a specific, recent, Western internet convention. The model is quietly
filling in preferences the user never stated, using whatever its training data
associates with an activity. Nothing in the output distinguishes "the user asked for
this" from "the model assumed this," which is exactly why the plan is rendered as an
editable form.

**Hybrid mode is not reproducible.** Two identical requests can yield different plans and
different critiques, so results can't be reliably reproduced or compared. Offline mode is
deterministic; only offline runs are used as regression baselines in the tests.

**A shared duration assumption disadvantages long-form genres.** Track count is derived
at 3.5 min/track (`AVG_TRACK_MIN`) because the CSV has no length column. Classical and
ambient tracks are typically far longer, so a "40-minute" plan is more wrong the more it
leans on those genres — and section 5.1 shows wind-downs lean on them heavily.

**The genre map creates a hub effect around pop.** Partial credit for "near" genres is
asymmetric in practice: `pop` sits adjacent to `indie pop`, `synthwave`, and `edm`, so
pop-ish songs collect partial credit across many requests, while an isolated genre gets
credit only from an exact match.

### 5.3 Engineering limitations

- **REPAIR has no memory.** It fixes the highest-priority violation by a fixed kind
  ordering (`artist > genres > trajectory > energy`) and can undo its own previous swap.
  Concretely: the `genres` repair branch filters the pool by genre **without** keeping the
  energy band, so satisfying `genres` breaks `energy`, which the next iteration fixes by
  breaking `genres` again. The iteration cap contains the oscillation; it doesn't solve
  it. A visited-state set or a single combined cost function would.
- **No systematic LLM evaluation.** Plans and critiques are inspected by hand. I have no
  labelled set and no measured error rate, so every claim about Gemini's quality in this
  document is an observation from a handful of runs, not a metric.
- **Global violations aren't repaired.** `length` violations carry no track index and are
  only reported.
- **Single-taste model.** One favorite genre and one favorite mood per session; real taste
  is plural.

---

## 6. Potential Misuse and Prevention

**1. Prompt injection through the request box.** The user's free text is interpolated
directly into the Gemini prompt, so a crafted request could try to make the planner emit
absurd values or make the critic emit attacker-chosen text.
*Prevention (built, not aspirational):* the model can only return a **typed schema** —
integers and floats for the plan; a track number plus a fix value from a fixed enum for
the critique. `normalize_plan()` then clamps every field (energies to `[0,1]`, tolerance
to `[0.02, 0.5]`, track count to the catalog size, genre count to what's achievable) and
fixes contradictory trajectories. A directive naming a nonexistent track is dropped; a
`fix` value outside the enum becomes `None` and is ignored. Verified: `--tracks 999`
becomes 100, and a simulated planner crash returns a safe top‑k list instead of a
traceback. The blast radius of a malicious request is a mediocre playlist.

**2. Fabricated songs / fake authority.** An LLM asked to pick tracks will happily invent
them, and an invented track presented with a confident explanation is a lie the user
can't detect.
*Prevention:* the LLM is structurally barred from selecting. It names a slot and a
direction; `apply_llm_fixes` re-queries the recommender for the actual replacement.
Hallucinated songs are impossible, not merely unlikely. Relatedly, the UI labels the
active mode on every run, so agent output is never passed off as human curation.

**3. Hidden commercial steering (payola).** This is the misuse that would be easiest to
hide: add a per-artist boost to `FEATURE_WEIGHTS` or a promoted-artist bonus in the pool
filter and the output would look exactly as trustworthy as it does now.
*Prevention:* the weights are named constants in one module and are printed in the README;
explanations are generated **from the actual sub-scores** rather than written separately,
so a promoted pick could not produce a plausible reason; and `logs/agent.log` records the
plan and every pick with its score, so a run is auditable after the fact. The real
protection at product scale would be disclosure and an external audit — this project can
only make tampering *visible*.

**4. Emotional manipulation and engagement traps.** Trajectory control is the feature
most open to abuse: a `descending` plan is a sedation curve, and the same mechanism that
winds a listener down could be aimed at keeping a vulnerable or minor listener in a
low-mood loop, or at extending session length rather than serving the request.
*Prevention here:* the trajectory is always shown to the user (plotted as scheduled vs.
actual energy), it is always editable, and there is no engagement objective anywhere in
the code — nothing optimizes for time listened, because nothing optimizes at all. The
intended-use section states plainly that this is not for real users. At real scale I would
not consider mood-trajectory control safe to ship without explicit consent per session
and a hard prohibition on inferring mental state.

**5. Sending personal text to a third party.** In hybrid mode the request string is sent
to Google. A user typing something personal into the box has published it.
*Prevention:* offline is the **default** — the Gemini SDK is imported lazily, so with no
key there is no client and no request. The UI's Offline toggle goes further and *injects*
the deterministic planner and a no-op critic, so the app cannot reach the network even
when a key is present, and the badge states which mode is live. `.env` is gitignored and
no key is in the repo.

**6. Overstating what it is.** Calling this "AI-powered personalization" would be the
plainest misuse. It has no training, no user history, and no learning of any kind; it is a
weighted sum plus a planner.
*Prevention:* this model card and the README say so, the fallback path is flagged in the
output (`⚠️ Safe fallback: this is a plain top-k list`), and unmet constraints are
reported rather than hidden.

---

## 7. What Surprised Me While Testing Reliability

**The self-correcting loop was the least stable part of the system.** I expected REPAIR to
be the safety net; it turned out to need a safety net of its own. On *"high energy party
set, 5 songs, no repeated artists, at least 5 genres"* the log shows it swapping track 1
back and forth — `Sunrise City → Sunlit Dub` (to fix genres), `Sunlit Dub → Sunrise City`
(to fix energy), five times — until `MAX_REPAIR_ITERS = 8` stopped it. Every individual
swap was *correct* for the violation it targeted. The bug wasn't a bad decision, it was a
sequence of locally-correct decisions with no memory, and the cap I had added defensively
turned out to be the only thing standing between the demo and an infinite loop. **A
self-correcting loop without a budget is an infinite loop**, and I only learned that by
writing a request the catalog couldn't satisfy.

**The AI's critique was better than my rule, and its fix was worse than the problem.**
This one genuinely surprised me. Gemini looked at a finished wind-down playlist and
flagged something my deterministic checker had passed: *"Energy increases from 0.24 to
0.27 at the end of the playlist, interrupting the gradual wind-down."* It was right — a
+0.03 rise sits inside my 0.12 tolerance, so my validator had no opinion about it. Then it
asked for a replacement, and the recommender's best available swap had energy **0.30** —
making the bump it complained about *larger*, and cutting that track's fit from 0.49 to
0.35. Higher-quality judgment and a worse outcome, in the same operation. That result is
the strongest argument for the design I'd already chosen for other reasons: because the
model had judgment but not authority, its bad call cost 0.14 of fit instead of corrupting
the playlist, and the mandatory deterministic re-check confirmed every hard constraint
still held. It also taught me the fix I haven't built: a swap should have to *measurably
improve* the metric it was requested for, or be rejected.

**Two words changed the output more than any code I wrote that day.** The keyword parser
read *"focus session"* and found no genre, so `normalize_plan` defaulted to `pop` — the
wrong seed for a study playlist, and the deterministic system had no way to know that.
Gemini read the same two words as `lofi` + `acousticness=0.6` and average fit rose from
0.55 to 0.61 on the identical request, with two tracks at 0.95. Keyword parsing handles
*syntax*; the LLM was adding *world knowledge* I could never enumerate in a regex. The
uncomfortable half of that lesson is in section 5.2: the thing that made it better is also
an unexamined cultural assumption, and I couldn't have one without the other.

**Nothing I tried could make it crash.** I expected the fragile parts to be the edge
cases, so I aimed at them: 999 tracks against a 100-song catalog, contradictory
constraints, an invalid genre *and* mood together, out-of-range values (`energy=2.0`,
`acousticness=-1.0`), deleted API keys, a simulated exception inside the planner. Every one
returned a usable playlist. What surprised me was *where* the robustness came from — not
from careful code everywhere, but from three narrow choke points that everything must pass
through: `normalize_plan` for input, the iteration cap for looping, and one try/except for
the whole pipeline. Reliability came from a few well-placed constraints far more than from
broad defensive coding.

---

## 8. Collaboration with AI During This Project

I used **Claude** throughout, as a pair programmer rather than a code generator: I
described what I wanted, argued with what came back, and kept the parts I could justify.
It was fastest at things I could verify quickly — regexes, dataclass boilerplate, the
Streamlit layout, growing the catalog from 20 to 100 rows — and least reliable on
anything involving an external API's actual behavior. My working rule became: **accept the
structure, verify every claim about the outside world.**

### A helpful suggestion: filter to an energy band *before* scoring

My "wind-down" playlists barely wound down. My assumption was that the energy weight was
too low, and I was about to raise it — which would have meant editing
`recommender.py` and invalidating the Module‑3 evaluation the whole project rests on.

Claude diagnosed it differently: energy is 20% of the score, so with mood at 32% and genre
at 26%, a well-matched high-energy track will always outrank a mediocre correctly-paced
one. Raising the weight would trade one distortion for another. Instead it suggested a
**hard pre-filter**: for each slot, reduce the pool to songs within `energy_tolerance` of
that slot's target, then let the *unchanged* scorer rank whatever survives — with an
automatic widening step when the band comes up empty, so a sparse catalog can't produce an
empty playlist.

That was the right call and it's the load-bearing idea in ACT
([src/agent.py](src/agent.py) — `build_playlist`). It separated the two concerns cleanly:
**structure is a filter, taste is a ranking.** The trajectory started actually appearing
in the output (0.71 → 0.40 across 11 tracks), the engine stayed untouched, and the visible
cost — track 1 of the gym warm-up scoring only 0.31 — is an *honest* trade I can point at
and explain, which is exactly what a hidden weight change would have prevented me from
doing. The same conversation produced the `planner=` / `critic=` injection seams, which
are why the tests, the offline toggle, and the human profile editor all work through one
mechanism.

### A flawed suggestion: a Gemini response schema the API rejects

Claude wrote the first version of the Gemini structured-output schema (`SessionPlanLLM` in
[src/agent.py](src/agent.py)) the way a Python developer naturally would, and the way it
had written every other dataclass in the project: `Optional[float]` for
`target_minutes`, because a request might not mention a duration, with sensible defaults
on several fields.

It was clean, idiomatic, well-typed Python — and Gemini's structured-output endpoint
returned **HTTP 400** on every call. The API's JSON-schema conversion rejects
nullable/optional and defaulted fields. The advice was confidently wrong about the
behavior of a system outside the code, and it was wrong in the most plausible-looking way
possible, which is why I lost real time to it: the traceback pointed at the API call, not
at the schema, so I first went looking for a bad model name and a bad key. Worse, my
fallback logic *worked* — every failure was silently caught and routed to the rule-based
parser, so the app kept producing playlists and the only symptom was `PLAN via rule-based
parser` in a log I wasn't reading closely. **A good guardrail hid the bug from me.**

The fix was to make every field required and simply-typed, and encode "no duration given"
as the sentinel `target_minutes = 0`, converted back to `None` immediately after parsing.
Both the constraint and the reason are now recorded in a comment above the schema so I
don't reintroduce it, and the same all-required rule is applied to the `Critique` schema.

What I took from it: an LLM's confidence is uncorrelated with whether it has ever observed
the API it's describing. It reasons fluently about *my* code and guesses about
*everyone else's* — so anything crossing a boundary I can't inspect needs a real call
against the real endpoint before I believe it. It also changed how I log: `_warn_once` now
surfaces the *reason* a fallback fired, because a fallback that engages silently is
indistinguishable from success.

*(This continued a pattern from Modules 1–3, where AI suggested a boolean
`likes_acoustic` flag — I pushed back for a numeric target that fits the closeness math —
and a "prefer higher" tie-breaker that would have slowly biased results toward danceable
songs, which we made symmetric instead.)*

---

## 9. Evaluation

### 9.1 Agent-level (Module 4)

| Test | Request | Result |
| --- | --- | --- |
| End-to-end, descending | *"40-minute focus session that gradually winds down, no repeated artists, at least 3 genres"* | 11 tracks, energy 0.71 → 0.40, 11 unique artists, 6 genres, **0 violations** |
| End-to-end, ascending | *"6 songs that build up for an upbeat gym warm-up"* | energy 0.42 → 0.85, BPM 78 → 122, **0 violations** |
| AI path | same as row 1, with a key | Gemini inferred `lofi`/`acousticness=0.6`; avg fit 0.55 → **0.61**; critique caught a sub-tolerance energy bump; its fix made the bump worse |
| Infeasible | *"high energy party set, 5 songs, no repeated artists, at least 5 genres"* | REPAIR oscillated, cap stopped it at 8, **3 residual violations reported honestly** |
| Clamping | `--tracks 999` | clamped to 100, ran, reported per-track residuals |
| Crash injection | planner raises | safe top‑k fallback, `fell_back=True`, no traceback |
| Test suite | `pytest -q` | **15 passed in 0.10s**, all offline (keys deleted by fixture) |

The suite verifies the properties that matter rather than exact outputs: REPAIR always
terminates; `max_per_artist=1` yields unique artists; the validator flags the *correct*
track index; a descending schedule is monotonic; tracks 2..n really receive `prev_song`;
and an actionable AI directive **actually changes** the playlist (asserted by running the
same plan with and without a critic and diffing the flagged slot).

### 9.2 Scorer-level (carried forward from Module 3)

Four archetype listeners — Happy Pop, Chill Lofi, EDM Hype, Acoustic Folk — behaved as a
content-based scorer should. Happy Pop and Chill Lofi share **no** songs, because they ask
for opposite values on the two features that move the needle most. EDM Hype and Acoustic
Folk are likewise mirror images. But Happy Pop and EDM Hype *overlap* substantially: both
want high energy and low acousticness and differ only on genre and mood, so they diverge
at the top of the list and converge in the middle. The scorer correctly treats
"energetic and not acoustic" as common ground between two otherwise different tastes.

The result I found most instructive: **"Gym Hero," labelled *intense*, ranked 3rd for the
*happy* pop listener.** It nails genre and energy — two of the heaviest features — and the
only thing it gets wrong is the mood, which is one ingredient among five. Valid behavior,
and a direct demonstration of the weighting bias in section 5.1.

Adversarial profiles (`python -m experiments.adversarial_profiles`) confirmed graceful
degradation in all four cases: contradictory preferences resolve toward whichever
high-weight features *can* be satisfied; an invalid genre **and** mood falls back to
numeric closeness with honestly low scores (~0.35); out-of-range inputs are floored by the
`max(0.0, …)` clamp instead of producing negative scores; and the impossible
"acoustic metal" case exposed that a 0.14-weight feature can be overridden entirely. **No
profile crashed the recommender.**

The weight-sensitivity experiment (`python -m experiments.weight_shift_test`) doubled
energy and halved genre: the top‑5 **order did not change** and all scores stayed in
`[0,1]` (`score_song` divides by the sum of active weights). Surprisingly the
genre-*neighbour* songs went **up** — their proximity to the energy target more than
offset the halved genre credit. A weight shift only reorders results when it changes who
wins a genuine trade-off.

---

## 10. Future Work

Ordered by how much each would improve *responsibility*, not features:

1. **Measure the LLM instead of describing it.** Build a labelled set of requests with
   expected plans, and score both parsers against it. Every claim in section 5.2 and 7 is
   currently an anecdote.
2. **Require repairs to prove themselves.** Accept a swap only if it measurably improves
   the metric that triggered it — the exact failure in section 7.
3. **Give REPAIR a memory.** A visited-state set or one combined cost function, replacing
   the kind-priority ordering, to end the oscillation instead of capping it.
4. **Keep the energy band during genre repair.** The single concrete bug behind the
   oscillation.
5. **Add a mood map.** Partial credit for near moods, mirroring the genre map, to stop the
   32% cliff between `chill` and `relaxed`.
6. **Fill the energy tails across more genres**, and add a track-length column so
   durations stop being an estimate that penalizes long-form music.
7. **Show provenance per plan field** in the UI — "you said this" vs. "the model assumed
   this" — so the cultural priors in section 5.2 are visible rather than inferred.
8. **Multi-seed taste** (several genres/moods), and collaborative filtering for actual
   discovery, with an explicit diversity floor so the top of a list can't collapse into one
   genre.

---

## 11. Personal Reflection

VibeMatch 1.0 taught me that a recommender is math on a song's traits: turn taste into
numbers, score, sort. VibeMatch 2.0 taught me that generating output is the easy half, and
**verifying it is the whole engineering problem.** Getting a playlist took an afternoon.
Proving it matched the request took a typed plan, a validator that names the guilty track,
a repair loop with a budget, and a test suite that runs with the API keys deleted.

The idea I'll take forward is narrower than "use AI carefully." It's this: *make the
uncertain part replaceable.* Because PLAN and CHECK are injection seams, the same
mechanism gives me offline tests, a network kill switch, and a human override in the UI. I
built those for three different reasons and they turned out to be one requirement — be able
to substitute your own judgment for the model's. Everything I'd defend about this project
follows from it, including the decision that the LLM may say *what looks wrong* but never
*which song to play*. The run where the model's critique was sharp and its fix was bad is
the moment that stopped being a design preference and became a conclusion.

The part I'm most glad I kept is the output that admits defeat — *"4 distinct genres,
wanted ≥ 5."* It would have been easy to drop that constraint quietly and ship a playlist
that looked perfect. Building a system that says what it couldn't do taught me more than
any of the runs where everything worked.
