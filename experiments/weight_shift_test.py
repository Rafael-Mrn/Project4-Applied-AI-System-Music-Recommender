"""
Weight-shift experiment: double energy's weight, halve genre's weight.

Run with:  python -m experiments.weight_shift_test

Non-intrusive: instead of editing recommender.py, we temporarily swap the
module-level FEATURE_WEIGHTS (score_song reads it by name at call time), run the
ranking, then restore the original. This lets us compare baseline vs shifted
side by side for the SAME profile without changing production code.
"""
import src.recommender as R

# The valid existing profile from main.py (a "lofi study / chill" listener).
PROFILE = {
    "favorite_genre": "lofi",
    "favorite_mood": "chill",
    "target_energy": 0.40,
    "target_acousticness": 0.85,
    "target_valence": 0.60,
    "target_danceability": 0.55,
}


def top5(songs):
    """Return the current-weights top 5 as a list of (title, score)."""
    return [(s["title"], score) for s, score, _ in R.recommend_songs(PROFILE, songs, k=5)]


def main() -> None:
    """Print baseline vs weight-shifted rankings and check scores stay in [0, 1]."""
    songs = R.load_songs("data/songs.csv")

    baseline_weights = dict(R.FEATURE_WEIGHTS)
    shifted_weights = dict(baseline_weights)
    shifted_weights["energy"] *= 2      # 0.20 -> 0.40
    shifted_weights["genre"] /= 2       # 0.26 -> 0.13

    baseline = top5(songs)

    # Temporarily apply the shifted weights, then restore.
    R.FEATURE_WEIGHTS = shifted_weights
    try:
        shifted = top5(songs)
    finally:
        R.FEATURE_WEIGHTS = baseline_weights

    print(f"Baseline weights : {baseline_weights}  (sum={sum(baseline_weights.values()):.2f})")
    print(f"Shifted weights  : {shifted_weights}  (sum={sum(shifted_weights.values()):.2f})")
    print()
    print(f"{'#':<2} {'BASELINE':<28} {'SHIFTED (2x energy, 0.5x genre)':<28}")
    print("-" * 62)
    for i, (base, shift) in enumerate(zip(baseline, shifted), start=1):
        print(f"{i:<2} {base[0]:<20}{base[1]:>5.2f}   {shift[0]:<20}{shift[1]:>5.2f}")

    all_scores = [s for _, s in baseline + shifted]
    print()
    print(f"Math check: all scores in [0, 1]? "
          f"{all(0.0 <= s <= 1.0 for s in all_scores)} "
          f"(min={min(all_scores):.2f}, max={max(all_scores):.2f})")


if __name__ == "__main__":
    main()
