"""
Command line runner for the Music Recommender Simulation.

This file helps you quickly run and test your recommender.

You will implement the functions in recommender.py:
- load_songs
- score_song
- recommend_songs
"""

from src.recommender import load_songs, recommend_songs


def main() -> None:
    songs = load_songs("data/songs.csv")
    print(f"Loaded songs: {len(songs)}")

    # Taste profile: a "lofi study / chill" listener.
    # Keys mirror the UserProfile dataclass fields so the functional and OOP
    # paths share the same feature set. Tempo is intentionally absent -- its
    # target is the previously played song (session pacing), not a stored pref.
    user_prefs = {
        "favorite_genre": "lofi",
        "favorite_mood": "chill",
        "target_energy": 0.40,          # calm, not hype
        "target_acousticness": 0.85,    # strongly prefers acoustic/organic textures
        "target_valence": 0.60,         # tie-breaker: gently positive
        "target_danceability": 0.55,  # tie-breaker: moderate groove
    }

    recommendations = recommend_songs(user_prefs, songs, k=5)

    print("\nTop recommendations:\n")
    for rec in recommendations:
        # You decide the structure of each returned item.
        # A common pattern is: (song, score, explanation)
        song, score, explanation = rec
        print(f"{song['title']} - Score: {score:.2f}")
        print(f"Because: {explanation}")
        print()


if __name__ == "__main__":
    main()
