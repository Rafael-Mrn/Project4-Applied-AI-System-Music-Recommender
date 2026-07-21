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

Use this section to document the experiments you ran. For example:

- What happened when you changed the weight on genre from 2.0 to 0.5
- What happened when you added tempo or valence to the score
- How did your system behave for different types of users

---

## Limitations and Risks

Summarize some limitations of your recommender.

Examples:

- It only works on a tiny catalog
- It does not understand lyrics or language
- It might over favor one genre or mood

You will go deeper on this in your model card.

---

## Reflection

Read and complete `model_card.md`:

[**Model Card**](model_card.md)

Write 1 to 2 paragraphs here about what you learned:

- about how recommenders turn data into predictions
- about where bias or unfairness could show up in systems like this



