# 🎵 Music Recommender Simulation

## Project Summary

In this project you will build and explain a small music recommender system.

Your goal is to:

- Represent songs and a user "taste profile" as data
- Design a scoring rule that turns that data into recommendations
- Evaluate what your system gets right and wrong
- Reflect on how this mirrors real world AI recommenders

My version is a small, content-based music recommender. It represents each song
by its attributes (genre, mood, energy, tempo, acousticness, and more) and a
listener as a compact taste profile, then scores every song by how closely its
attributes match that profile — rewarding songs near the user's preference rather
than just high or low values. Songs are ranked by score and the top matches are
returned, each with a plain-language explanation of why it was picked. The goal
is a transparent, interpretable simulation of how real recommenders turn data
into predictions, so I can experiment with the scoring rule and see exactly what
the system gets right and wrong.

---

## How The System Works

Real-world platforms like Spotify and YouTube predict what you'll love next by
blending two ideas: collaborative filtering (learning from the behavior of
millions of other users) and content-based filtering (matching the attributes of a song to a profile of what you already enjoy). At their scale this runs on deep neural networks over listening history, raw audio, text, and context like time of day. My version is a small, transparent slice of the content-based half by scoring each song purely on how closely its own attributes
match a single user's stated taste. I prioritize interpretability over
accuracy — every recommendation can be explained in one sentence — and I use a
weighted, closeness-based scoring rule that rewards songs near the user's
preference rather than songs with simply higher or lower values.

**Features each `Song` uses:** `genre`, `mood`, `energy`, `tempo_bpm`,
`acousticness`, plus `valence` and `danceability` as tie-breakers. (`id`,
`title`, and `artist` are carried for identity/display but not scored.)

**What the `UserProfile` stores:** `favorite_genre`, `favorite_mood`,
`target_energy`, and `likes_acoustic` — a compact description of the listener's
taste that the scorer compares each song against.

**How the `Recommender` computes a score (Scoring Rule):** each feature is turned
into a closeness value in `[0, 1]`, where `1` is a perfect match. Numeric
features use `1 − |song_value − target|` (tempo is normalized to 0–1 first, and
its target is the *previous* song, so recommendations keep a steady pace).
Categorical features match by lookup — mood is exact-match, and genre uses a
small **genre-map** so near genres (e.g. `pop` ≈ `indie pop`) score partial
credit instead of zero. These sub-scores are combined in a weighted sum whose
weights sum to `1.0`, so the final score is a clean 0–1 "fit":

```
Score = 0.32·mood + 0.26·genre + 0.20·energy + 0.14·acousticness + 0.08·tempo
```

Mood carries the most weight, then genre, energy, acousticness, and tempo last.

**How songs are chosen (Ranking Rule):** every song is scored, the list is sorted
by score (highest first), ties are broken using `valence`/`danceability`
closeness, and the top `k` are returned. Scoring measures one song; ranking turns
those scores into an ordered list — we need both to make a recommendation.

---

## Getting Started

### Setup

1. Create a virtual environment (optional but recommended):

   ```bash
   python -m venv .venv
   source .venv/bin/activate      # Mac or Linux
   .venv\Scripts\activate         # Windows

2. Install dependencies

```bash
pip install -r requirements.txt
```

3. Run the app:

```bash
python -m src.main
```

### Running Tests

Run the starter tests with:

```bash
pytest
```

You can add more tests in `tests/test_recommender.py`.

---

## Sample Recommendation Output

Below is real output from `python -m src.main` for a "lofi study / chill"
listener. Notice the genre-map at work: `ambient` and `jazz` score partial
credit as near-neighbors of `lofi`, so they rank above unrelated genres.

Taste profile used:

```python
{
    "favorite_genre": "lofi",
    "favorite_mood": "chill",
    "target_energy": 0.40,
    "target_acousticness": 0.85,
    "target_valence": 0.60,
    "target_danceability": 0.55,
}
```

Output:

```
Loaded songs: 20

Top recommendations:

Library Rain - Score: 0.99
Because: Matches your mood (chill); Same genre you like (lofi); Energy 0.35 is very close to your target 0.4; Acousticness 0.86 is very close to your target 0.85

Midnight Coding - Score: 0.97
Because: Matches your mood (chill); Same genre you like (lofi); Energy 0.42 is very close to your target 0.4; Acousticness 0.71 is very close to your target 0.85

Spacewalk Thoughts - Score: 0.82
Because: Matches your mood (chill); Similar genre (ambient ~ lofi); Energy 0.28 is very close to your target 0.4; Acousticness 0.92 is very close to your target 0.85

Focus Flow - Score: 0.64
Because: Different mood (focused, you like chill); Same genre you like (lofi); Energy 0.4 is very close to your target 0.4; Acousticness 0.78 is very close to your target 0.85

Coffee Shop Stories - Score: 0.50
Because: Different mood (relaxed, you like chill); Similar genre (jazz ~ lofi); Energy 0.37 is very close to your target 0.4; Acousticness 0.89 is very close to your target 0.85
```

**Screenshot or video** *(optional)*: <!-- Insert a screenshot or demo video link here -->

---

## Experiments You Tried

I stress-tested the scoring logic with adversarial / edge-case profiles —
profiles built to trick the scorer or expose unexpected behavior. These live in
`experiments/adversarial_profiles.py` (run with
`python -m experiments.adversarial_profiles`) rather than in the tests, because
the goal is to observe output.

### Profile 1 — Conflicting preferences: a SAD mood but VERY HIGH energy

`mood=melancholy, genre=edm, energy=0.95, acousticness=0.10`

```
Neon Pulse              0.64  edm/euphoric  energy=0.95 acoustic=0.03
Gym Hero                0.50  pop/intense  energy=0.93 acoustic=0.05
Sunrise City            0.47  pop/happy  energy=0.82 acoustic=0.18
Night Drive Loop        0.45  synthwave/moody  energy=0.75 acoustic=0.22
Moonlit Sonata Redux    0.45  classical/melancholy  energy=0.3 acoustic=0.95
```

**Observation:** the scorer resolved the contradiction in favor of the
higher-weighted features that *could* be satisfied — genre (edm) and energy
(0.95) — so it returned hype tracks. The one song that actually matched the
requested `melancholy` mood (Moonlit Sonata) landed **last**, because its genre
and energy were far off. Conflicting inputs don't break it; it returns a
compromise skewed toward whichever matching features carry the most weight.

### Profile 2 — Nonexistent genre AND mood (graceful degradation)

`genre=polka, mood=triumphant, energy=0.50, acousticness=0.50`

```
Island Time             0.35  reggae/carefree  energy=0.5 acoustic=0.4
Midnight Blues          0.35  blues/soulful  energy=0.48 acoustic=0.6
Velvet Whisper          0.34  r&b/romantic  energy=0.45 acoustic=0.35
Dusty Backroads         0.33  country/nostalgic  energy=0.55 acoustic=0.68
Midnight Coding         0.32  lofi/chill  energy=0.42 acoustic=0.71
```

**Observation:** no song matches the (invalid) genre or mood, so those anchors
score 0 for everyone. Rather than crashing, the ranking falls back to numeric
closeness — songs nearest `energy=0.5` / `acousticness=0.5` rise to the top. All
scores are low (~0.35), which honestly signals "weak fit."

### Profile 3 — Impossible combo: aggressive metal that is fully ACOUSTIC

`genre=metal, mood=aggressive, energy=0.95, acousticness=0.95`

```
Iron Veins              0.85  metal/aggressive  energy=0.98 acoustic=0.02
Storm Runner            0.37  rock/intense  energy=0.91 acoustic=0.1
Dusty Backroads         0.24  country/nostalgic  energy=0.55 acoustic=0.68
Rooftop Lights          0.24  indie pop/happy  energy=0.76 acoustic=0.35
Coffee Shop Stories     0.23  jazz/relaxed  energy=0.37 acoustic=0.89
```

**Observation:** the most revealing result. Iron Veins matches genre, mood, and
energy perfectly but has almost *zero* acousticness — the exact opposite of what
was asked — yet it still scores **0.85** and wins easily. Because acousticness
carries only 0.14 weight, one strongly-violated low-weight feature can't
override three satisfied high-weight ones. **A low-weight feature can be
completely ignored if everything else agrees** — useful to know for tuning.

### Profile 4 — Out-of-range values (energy 2.0, acousticness -1.0)

`genre=lofi, mood=chill, energy=2.0, acousticness=-1.0`

```
Library Rain            0.63  lofi/chill  energy=0.35 acoustic=0.86
Midnight Coding         0.63  lofi/chill  energy=0.42 acoustic=0.71
Spacewalk Thoughts      0.49  ambient/chill  energy=0.28 acoustic=0.92
Focus Flow              0.28  lofi/focused  energy=0.4 acoustic=0.78
Coffee Shop Stories     0.14  jazz/relaxed  energy=0.37 acoustic=0.89
```

**Observation:** impossible targets don't crash or produce negative scores — the
`max(0.0, ...)` clamp in `_closeness` floors both numeric features at 0, so
ranking is driven entirely by the valid `mood=chill` / `genre=lofi` anchors.
The two exact lofi/chill matches tie at 0.63 and are separated by the
valence/danceability tie-breaker.

### Overall takeaways

- **No profile crashed the recommender** — invalid genres, unknown moods, and
  out-of-range numbers all degrade gracefully.
- **Weights decide who wins a contradiction.** When preferences conflict, the
  result leans toward the features with the highest weight (mood/genre), and a
  low-weight feature like acousticness can be effectively overridden.
- **Low scores are meaningful.** When nothing fits well (Profile 2), scores stay
  low across the board, which is the system honestly reporting a poor match
  rather than pretending.

### Weight-shift test — double energy, halve genre

I tested how sensitive the rankings are to the weights by **doubling energy
(0.20 -> 0.40) and halving genre (0.26 -> 0.13)** for the valid lofi/chill
profile. This was done *without editing recommender.py*: the experiment in
`experiments/weight_shift_test.py` (run with
`python -m experiments.weight_shift_test`) temporarily swaps the module-level
`FEATURE_WEIGHTS`, runs the ranking, then restores it in a `finally` block.

```
Baseline weights : {'mood': 0.32, 'genre': 0.26, 'energy': 0.2, 'acousticness': 0.14, 'tempo': 0.08}  (sum=1.00)
Shifted weights  : {'mood': 0.32, 'genre': 0.13, 'energy': 0.4, 'acousticness': 0.14, 'tempo': 0.08}  (sum=1.07)

#  BASELINE                     SHIFTED (2x energy, 0.5x genre)
--------------------------------------------------------------
1  Library Rain         0.99   Library Rain         0.98
2  Midnight Coding      0.97   Midnight Coding      0.97
3  Spacewalk Thoughts   0.82   Spacewalk Thoughts   0.88
4  Focus Flow           0.64   Focus Flow           0.67
5  Coffee Shop Stories  0.50   Coffee Shop Stories  0.59

Math check: all scores in [0, 1]? True (min=0.50, max=0.99)
```

**More accurate, or just different?** *Just different.* The top 5 stayed in the
**same order** -- only the scores moved. The leading songs are lofi tracks with
energy near the 0.40 target, so they win on genre *and* energy at once; changing
the balance between those two weights can't dislodge them.

The surprising bit: the genre-*neighbor* songs went **up**, not down.
Spacewalk Thoughts (ambient ~ lofi) rose 0.82 -> 0.88 and Coffee Shop Stories
(jazz ~ lofi) rose 0.50 -> 0.59, because doubling energy (they sit close to the
target) more than offset their halved genre credit.

**Math stays valid** even though the shifted weights sum to 1.07: `score_song`
divides by the sum of the *active* weights, so every score remained in [0, 1]
(confirmed by the script's own check). A weight shift only reorders results when
it changes which song wins a genuine trade-off between the two features; when the
top candidates satisfy both at once, the ranking is robust and the shift just
rescales the scores.

---

## Limitations and Risks

This is a small, content-based simulation, so it has real limits. The
[model card](model_card.md) goes deeper; here are the main ones:

- **Tiny catalog (20 songs).** Most genres have only one song, so results run out
  fast. A user with a niche taste quickly gets filled with weaker matches.
- **Uneven data creates a filter bubble.** Energy values cluster low and high
  with a gap between 0.55 and 0.72, so a "moderate energy" listener is never
  close to any song. Common moods like `chill` appear on several songs while most
  moods appear on just one, so rare-mood users are underserved. (See the
  adversarial experiments above.)
- **Content-based only — no discovery.** It recommends songs similar to what you
  already like. It never learns from other listeners, so it can't surprise you
  with something new (no collaborative filtering).
- **It ignores meaning.** There are no lyrics, language, or artist context — only
  numeric attributes and genre/mood labels.
- **Weights can hide a bad match.** Because mood, genre, and energy carry most of
  the weight, a song can win on those and quietly ignore a low-weight feature
  like acousticness (e.g. the "acoustic metal" experiment above).
- **Exact-match mood is brittle.** Mood must match the label exactly. There's no
  sense that `chill` and `relaxed` are close, so a near-miss scores zero on a
  feature worth 32% of the score.
- **Labels are trusted blindly.** If a song's genre, mood, or feature values are
  wrong or biased in the CSV, the recommendations inherit that error.

**Risk:** at real scale, a system like this can trap listeners in a narrow loop
of familiar music and quietly bury smaller or harder-to-label artists.

---

## Reflection

Read and complete `model_card.md`:

[**Model Card**](model_card.md)

There were multiple moments throughout this project that tought me new concepts I was not aware of. While going over limitations and bias, I learned that even though with the help of Claude I had developed a robust algorithm as demonstrated by my edge cases, the dataset presented a real bias. This shifted my perspective from the complexity of an algorithm to the data and its importance in actually providing a service that can meet a real need. 

AI tools helped me build faster, especially the scoring rule, the genre map, and the experiment scripts. But I still had to check the decisions. I pushed back on using a boolean for acousticness, so we switched to a number target that fit the math. I also caught that a "prefer higher" tie-breaker would slowly bias results toward danceable songs, so we made it symmetric instead. And I verified the math myself, checking that every score stayed between 0 and 1 after the weight-shift test.

What surprised me was how a simple weighted sum can still feel like a real recommendation. There is no machine learning here, just points added up, yet the top 5 lists felt intuitive and the plain-language reasons made it feel smart.

If I extended this, I would grow the dataset and spread it out evenly, add a mood map like the genre map, and mix in collaborative filtering so it can suggest new music instead of only more of the same.

