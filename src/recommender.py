import csv
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, asdict

@dataclass
class Song:
    """Represents a song and its scored attributes."""
    id: int
    title: str
    artist: str
    genre: str
    mood: str
    energy: float
    tempo_bpm: float
    valence: float
    danceability: float
    acousticness: float

@dataclass
class UserProfile:
    """Represents a user's taste preferences as target values."""
    favorite_genre: str
    favorite_mood: str
    target_energy: float
    target_acousticness: float
    # Tie-breaker targets, used only when main scores tie.
    target_valence: float = 0.5
    target_danceability: float = 0.5

class Recommender:
    """OOP wrapper over the functional scoring/ranking logic."""
    def __init__(self, songs: List[Song]):
        """Store the catalog of Song objects to recommend from."""
        self.songs = songs

    def recommend(self, user: UserProfile, k: int = 5) -> List[Song]:
        """Rank the songs for `user` and return the top k Song objects."""
        # Adapt dataclasses to the dict shape score_song/recommend_songs expect,
        # so both paths share a single source of truth for scoring.
        user_prefs = asdict(user)
        ranked = recommend_songs(user_prefs, [asdict(s) for s in self.songs], k=k)
        # recommend_songs returns dicts; map back to the original Song objects by id.
        by_id = {s.id: s for s in self.songs}
        return [by_id[song_dict["id"]] for song_dict, _score, _reasons in ranked]

    def explain_recommendation(self, user: UserProfile, song: Song) -> str:
        """Return the plain-language reasons this song fits the user, as one string."""
        _score, reasons = score_song(asdict(user), asdict(song))
        return "; ".join(reasons)

def load_songs(csv_path: str) -> List[Dict]:
    """Load songs from a CSV into dicts, converting numeric columns to int/float."""
    int_fields = {"id", "tempo_bpm"}
    float_fields = {"energy", "valence", "danceability", "acousticness"}

    songs: List[Dict] = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            song: Dict = {}
            for key, value in row.items():
                if key in int_fields:
                    song[key] = int(value)
                elif key in float_fields:
                    song[key] = float(value)
                else:
                    song[key] = value
            songs.append(song)
    return songs

# --- Scoring configuration (see README "How The System Works") ---
# Weights sum to 1.0 so a perfect song scores exactly 1.0. Mood carries the
# most weight, then genre, energy, acousticness, and tempo last.
FEATURE_WEIGHTS = {
    "mood": 0.32,
    "genre": 0.26,
    "energy": 0.20,
    "acousticness": 0.14,
    "tempo": 0.08,
}

# Genre-map: genres listed as neighbors score partial credit instead of 0, so
# near styles (pop ~ indie pop) aren't treated as strangers. Treated as
# symmetric in _genre_score(), so each pair only needs listing once per side.
GENRE_NEIGHBORS = {
    "pop": {"indie pop", "synthwave", "edm"},
    "indie pop": {"pop", "rock"},
    "synthwave": {"pop", "edm"},
    "edm": {"synthwave", "pop"},
    "rock": {"metal", "indie pop"},
    "metal": {"rock"},
    "lofi": {"ambient", "jazz", "r&b"},
    "ambient": {"lofi", "classical"},
    "classical": {"ambient"},
    "jazz": {"lofi", "blues", "r&b"},
    "blues": {"jazz", "folk", "country"},
    "folk": {"country", "blues"},
    "country": {"folk", "blues"},
    "r&b": {"jazz", "hip hop", "funk", "lofi"},
    "hip hop": {"r&b", "funk"},
    "funk": {"hip hop", "r&b", "reggae"},
    "reggae": {"funk"},
}
GENRE_NEIGHBOR_CREDIT = 0.5

# Range used to normalize tempo (bpm) onto a 0-1 scale before comparing.
TEMPO_MIN, TEMPO_MAX = 60.0, 200.0


def _closeness(value: float, target: float) -> float:
    """Reward proximity to a target: 1.0 at a perfect match, 0.0 at max distance."""
    return max(0.0, 1.0 - abs(value - target))


def _normalize_tempo(bpm: float) -> float:
    """Map a bpm onto 0-1 so tempo can't dominate the other 0-1 features."""
    norm = (bpm - TEMPO_MIN) / (TEMPO_MAX - TEMPO_MIN)
    return max(0.0, min(1.0, norm))


def _genre_score(favorite: str, genre: str) -> float:
    """Exact genre = 1.0, a mapped neighbor = partial credit, otherwise 0.0."""
    if genre == favorite:
        return 1.0
    if genre in GENRE_NEIGHBORS.get(favorite, set()) or favorite in GENRE_NEIGHBORS.get(genre, set()):
        return GENRE_NEIGHBOR_CREDIT
    return 0.0


def _describe_numeric(name: str, value: float, target: float, closeness: float) -> str:
    """Turn a numeric closeness into a plain-language reason."""
    if closeness >= 0.85:
        quality = "very close to"
    elif closeness >= 0.6:
        quality = "near"
    else:
        quality = "far from"
    return f"{name.capitalize()} {value} is {quality} your target {target}"


def score_song(user_prefs: Dict, song: Dict, prev_song: Optional[Dict] = None) -> Tuple[float, List[str]]:
    """Score one song against user prefs (the Scoring Rule); return (score, reasons)."""
    # Note: valence/danceability are NOT scored here -- they are the tie-breaker
    # applied in recommend_songs() (the Ranking Rule). Tempo is scored only when
    # prev_song is given; weights renormalize over whatever features are used.
    reasons: List[str] = []
    subscores: Dict[str, float] = {}

    # --- categorical anchors ---
    s_mood = 1.0 if song["mood"] == user_prefs["favorite_mood"] else 0.0
    subscores["mood"] = s_mood
    if s_mood == 1.0:
        reasons.append(f"Matches your mood ({song['mood']})")
    else:
        reasons.append(f"Different mood ({song['mood']}, you like {user_prefs['favorite_mood']})")

    s_genre = _genre_score(user_prefs["favorite_genre"], song["genre"])
    subscores["genre"] = s_genre
    if s_genre == 1.0:
        reasons.append(f"Same genre you like ({song['genre']})")
    elif s_genre > 0.0:
        reasons.append(f"Similar genre ({song['genre']} ~ {user_prefs['favorite_genre']})")
    else:
        reasons.append(f"Unrelated genre ({song['genre']})")

    # --- numeric features (closeness to target) ---
    s_energy = _closeness(song["energy"], user_prefs["target_energy"])
    subscores["energy"] = s_energy
    reasons.append(_describe_numeric("energy", song["energy"], user_prefs["target_energy"], s_energy))

    s_acou = _closeness(song["acousticness"], user_prefs["target_acousticness"])
    subscores["acousticness"] = s_acou
    reasons.append(_describe_numeric("acousticness", song["acousticness"], user_prefs["target_acousticness"], s_acou))

    # --- tempo: pacing relative to the previous song (only if available) ---
    if prev_song is not None:
        s_tempo = _closeness(_normalize_tempo(song["tempo_bpm"]), _normalize_tempo(prev_song["tempo_bpm"]))
        subscores["tempo"] = s_tempo
        reasons.append(f"Tempo {song['tempo_bpm']} bpm keeps pace with the previous song ({prev_song['tempo_bpm']} bpm)")

    # --- weighted sum, renormalized over the features actually used ---
    total_weight = sum(FEATURE_WEIGHTS[f] for f in subscores)
    weighted = sum(FEATURE_WEIGHTS[f] * s for f, s in subscores.items())
    score = weighted / total_weight

    return round(score, 4), reasons

def _tiebreak_score(user_prefs: Dict, song: Dict) -> float:
    """Symmetric tie-breaker: valence/danceability closeness to target (higher is better)."""
    return (
        _closeness(song["valence"], user_prefs.get("target_valence", 0.5))
        + _closeness(song["danceability"], user_prefs.get("target_danceability", 0.5))
    )


def recommend_songs(user_prefs: Dict, songs: List[Dict], k: int = 5) -> List[Tuple[Dict, float, str]]:
    """Score, rank, and return the top k songs as (song, score, explanation) tuples."""
    # Score every song. *score_song(...) unpacks its (score, reasons) return
    # straight into each tuple -> (song, score, reasons).
    scored = [(song, *score_song(user_prefs, song)) for song in songs]

    # sorted() returns a NEW list and leaves the caller's `songs` untouched.
    # The key is (score, tie-breaker); reverse=True puts the best first, and
    # since higher is better for both, it also orders ties correctly.
    ranked = sorted(
        scored,
        key=lambda item: (item[1], _tiebreak_score(user_prefs, item[0])),
        reverse=True,
    )

    return [(song, score, "; ".join(reasons)) for song, score, reasons in ranked[:k]]
