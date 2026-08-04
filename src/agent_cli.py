"""
Command-line entry point for the agentic playlist workflow.

Usage:
    python -m src.agent_cli "a 40-minute focus session that gradually winds down,
        no repeated artists, at least 3 genres"
    python -m src.agent_cli "chill lofi study set" --tracks 6 --verbose

Offline by default. If GEMINI_API_KEY (or GOOGLE_API_KEY) is set and `google-genai`
is installed, the PLAN and CHECK steps use the Gemini API automatically; otherwise the
agent runs fully deterministically. It never crashes offline.
"""

import argparse
import sys

from src.agent import run_agent

DEFAULT_REQUEST = (
    "a 40-minute focus session that gradually winds down, "
    "no repeated artists, at least 3 genres"
)


def _load_dotenv_if_available() -> None:
    """Best-effort .env load so GEMINI_API_KEY can live in a local .env file."""
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except Exception:  # noqa: BLE001 - dotenv is optional
        pass


def _format_result(result) -> str:
    lines = []
    lines.append(f"mode: {result.mode}")
    if result.fell_back:
        lines.append("(!) agent fell back to a plain top-k recommendation")

    plan = result.plan
    if plan is not None:
        lines.append("")
        lines.append(
            f"Plan: {plan.num_tracks} tracks | trajectory={plan.energy_trajectory} "
            f"({plan.start_energy:.2f} -> {plan.end_energy:.2f}) | "
            f"genre~{plan.favorite_genre} | mood~{plan.favorite_mood} | "
            f">={plan.min_distinct_genres} genres | <={plan.max_per_artist}/artist"
        )

    lines.append("")
    lines.append("Playlist:")
    for i, item in enumerate(result.playlist, start=1):
        s = item.song
        lines.append(
            f"  {i:>2}. {s['title']} - {s['artist']}  "
            f"[{s['genre']}/{s['mood']}] energy={s['energy']:.2f} score={item.score:.2f}"
        )
        lines.append(f"      because: {item.explanation}")

    if result.violations:
        lines.append("")
        lines.append("Could not fully satisfy:")
        for v in result.violations:
            lines.append(f"  - [{v.kind}] {v.detail}")

    if result.notes:
        lines.append("")
        lines.append("Gemini critique notes:")
        for n in result.notes:
            lines.append(f"  - {n.detail}")

    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Agentic playlist builder over the rule-based recommender."
    )
    parser.add_argument("request", nargs="?", default=DEFAULT_REQUEST,
                        help="Free-text session request (quoted).")
    parser.add_argument("--tracks", type=int, default=None,
                        help="Override the number of tracks.")
    parser.add_argument("--minutes", type=float, default=None,
                        help="Override target duration in minutes (recomputes track count).")
    parser.add_argument("--csv", default="data/songs.csv",
                        help="Path to the song catalog CSV.")
    parser.add_argument("--verbose", action="store_true",
                        help="Verbose console logging (DEBUG).")
    args = parser.parse_args(argv)

    _load_dotenv_if_available()

    overrides = {}
    if args.tracks is not None:
        overrides["num_tracks"] = args.tracks
    elif args.minutes is not None:
        overrides["target_minutes"] = args.minutes

    result = run_agent(
        args.request,
        csv_path=args.csv,
        overrides=overrides or None,
        verbose=args.verbose,
    )
    print(_format_result(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
