"""
Adversarial / edge-case experiments for the recommender.

Run with:  python -m experiments.adversarial_profiles

These are exploratory -- we run unusual profiles and *observe* the top 5 to see
whether the scoring logic can be tricked or degrades gracefully. They live here
(not in tests/, which pin fixed expectations, and not in main.py, the clean demo
entry point) because the goal is observation, not assertion.
"""
from src.recommender import load_songs, recommend_songs

# Each profile is deliberately designed to stress one weakness of the scorer.
PROFILES = {
    "1. Conflicting: wants a SAD mood but VERY HIGH energy": {
        "favorite_genre": "edm",
        "favorite_mood": "melancholy",   # the only melancholy song is low-energy classical
        "target_energy": 0.95,           # ...but this demands high energy
        "target_acousticness": 0.10,
        "target_valence": 0.5,
        "target_danceability": 0.5,
    },
    "2. Nonexistent genre AND mood (graceful degradation)": {
        "favorite_genre": "polka",       # not in the catalog or the genre-map
        "favorite_mood": "triumphant",   # not in the catalog
        "target_energy": 0.50,
        "target_acousticness": 0.50,
        "target_valence": 0.5,
        "target_danceability": 0.5,
    },
    "3. Impossible combo: aggressive metal that is fully ACOUSTIC": {
        "favorite_genre": "metal",
        "favorite_mood": "aggressive",   # metal/aggressive song has acousticness 0.02
        "target_energy": 0.95,
        "target_acousticness": 0.95,     # ...but demands near-total acousticness
        "target_valence": 0.5,
        "target_danceability": 0.5,
    },
    "4. Out-of-range values (energy 2.0, acousticness -1.0)": {
        "favorite_genre": "lofi",
        "favorite_mood": "chill",
        "target_energy": 2.0,            # impossible; closeness should clamp to 0
        "target_acousticness": -1.0,     # impossible; closeness should clamp to 0
        "target_valence": 0.5,
        "target_danceability": 0.5,
    },
}


def main() -> None:
    """Run every adversarial profile and print its top 5 recommendations."""
    songs = load_songs("data/songs.csv")
    for name, prefs in PROFILES.items():
        print("=" * 72)
        print(name)
        print("-" * 72)
        for song, score, _explanation in recommend_songs(prefs, songs, k=5):
            print(
                f"{song['title']:<22} {score:>5.2f}  "
                f"{song['genre']}/{song['mood']}  "
                f"energy={song['energy']} acoustic={song['acousticness']}"
            )
        print()


if __name__ == "__main__":
    main()
