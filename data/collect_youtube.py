import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # fix macOS/conda duplicate OpenMP conflict

"""
Automated audio collection pipeline driven by data/players.yaml.

Uses yt-dlp's built-in YouTube search — no manual URL copying needed.

Setup:
    pip install yt-dlp pyyaml
    brew install ffmpeg          # macOS
    # or: conda install ffmpeg

Usage:
    # Download grunts + voice for ALL players in players.yaml
    python -m data.collect_youtube --all

    # Download only the 6 specifically requested players
    python -m data.collect_youtube --requested

    # Download only high-quality grunters (grunt_quality: high)
    python -m data.collect_youtube --all --min_quality high

    # One player by slug
    python -m data.collect_youtube --player nadal

    # Only grunts, skip voice (faster)
    python -m data.collect_youtube --requested --skip_voice

    # Dry-run: print what would be downloaded without doing it
    python -m data.collect_youtube --all --dry_run

    # Show all player slugs available
    python -m data.collect_youtube --list

Output layout:
    data/players/{slug}/grunts/*.wav
    data/players/{slug}/voice/*.wav
"""
import argparse
import subprocess
import tempfile
import shutil
from pathlib import Path
from typing import Optional

import yaml

from data.preprocess import segment_grunts
from data.audio_utils import save_audio


YAML_PATH = Path(__file__).parent / "players.yaml"
DEFAULT_OUTPUT = "data/players"

# Number of YouTube search results to download per query
GRUNT_RESULTS_PER_QUERY = 2
VOICE_RESULTS_PER_QUERY = 1


# ---------------------------------------------------------------------------
# YAML loading
# ---------------------------------------------------------------------------

def load_players(min_quality: Optional[str] = None):
    """
    Returns a flat list of player dicts from players.yaml.
    min_quality: None | 'medium' | 'high'
    """
    quality_rank = {"low": 0, "medium": 1, "high": 2}
    with open(YAML_PATH) as f:
        data = yaml.safe_load(f)

    all_players = []
    for section in ("requested", "atp", "wta"):
        all_players.extend(data.get(section, []))

    if min_quality:
        threshold = quality_rank[min_quality]
        all_players = [p for p in all_players
                       if quality_rank.get(p.get("grunt_quality", "low"), 0) >= threshold]

    return all_players


def get_player(slug: str):
    for p in load_players():
        if p["slug"] == slug or p["slug"].replace("_", " ") == slug.replace("_", " "):
            return p
    return None


# ---------------------------------------------------------------------------
# yt-dlp download helpers
# ---------------------------------------------------------------------------

def _yt_search_download(query: str, n_results: int, out_template: str) -> list[str]:
    """
    Search YouTube for `query`, download top `n_results` as WAV.
    Returns list of paths to downloaded files.
    """
    search_url = f"ytsearch{n_results}:{query}"
    cmd = [
        "yt-dlp",
        "--extract-audio",
        "--audio-format", "wav",
        "--audio-quality", "0",
        "--no-playlist",
        "--ignore-errors",
        "--quiet",
        "--no-warnings",
        "-o", out_template,
        search_url,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 and result.stderr:
        # Non-fatal: some videos are geo-restricted or age-gated
        print(f"    [warn] yt-dlp: {result.stderr.strip()[:120]}")

    # Find downloaded files
    out_dir = Path(out_template).parent
    return sorted(out_dir.glob("*.wav"))


def download_and_segment_grunts(player: dict, output_root: str, dry_run: bool = False) -> int:
    """Download match footage and segment into grunt clips."""
    slug = player["slug"]
    queries = player.get("grunt_queries", [])
    total_saved = 0

    grunt_dir = Path(output_root) / slug / "grunts"

    for query in queries:
        print(f"  [grunt] Search: \"{query}\"")
        if dry_run:
            continue

        with tempfile.TemporaryDirectory() as tmp:
            out_template = str(Path(tmp) / "%(id)s.%(ext)s")
            wav_files = _yt_search_download(query, GRUNT_RESULTS_PER_QUERY, out_template)

            for wav_path in wav_files:
                try:
                    n = segment_grunts(
                        input_path=str(wav_path),
                        player_name=slug,
                        output_dir=output_root,
                        top_db=28.0,
                    )
                    total_saved += n
                except Exception as e:
                    print(f"    [error] Segmentation failed for {wav_path.name}: {e}")

    if not dry_run:
        existing = list(grunt_dir.glob("*.wav")) if grunt_dir.exists() else []
        print(f"  → {slug}/grunts/ now has {len(existing)} clips (+{total_saved} new)")

    return total_saved


def download_voice_samples(player: dict, output_root: str, dry_run: bool = False) -> int:
    """Download interview/speech audio for speaker embedding."""
    slug = player["slug"]
    queries = player.get("voice_queries", [])
    voice_dir = Path(output_root) / slug / "voice"

    if not dry_run:
        voice_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    for query in queries:
        print(f"  [voice] Search: \"{query}\"")
        if dry_run:
            continue

        with tempfile.TemporaryDirectory() as tmp:
            out_template = str(Path(tmp) / "%(id)s.%(ext)s")
            wav_files = _yt_search_download(query, VOICE_RESULTS_PER_QUERY, out_template)

            for wav_path in wav_files:
                dest = voice_dir / f"voice_{saved:04d}.wav"
                shutil.copy2(str(wav_path), str(dest))
                saved += 1

    if not dry_run:
        existing = list(voice_dir.glob("*.wav")) if voice_dir.exists() else []
        print(f"  → {slug}/voice/ now has {len(existing)} clips")

    return saved


def process_player(player: dict, output_root: str,
                   skip_grunts: bool = False, skip_voice: bool = False,
                   dry_run: bool = False):
    name = player["display_name"]
    quality = player.get("grunt_quality", "?")
    print(f"\n{'[DRY RUN] ' if dry_run else ''}Player: {name}  (grunt_quality={quality})")

    if not skip_grunts:
        download_and_segment_grunts(player, output_root, dry_run)
    if not skip_voice:
        download_voice_samples(player, output_root, dry_run)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Collect tennis grunt audio from YouTube")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--all",       action="store_true", help="Process every player in players.yaml")
    group.add_argument("--requested", action="store_true", help="Process only the 6 specifically requested players")
    group.add_argument("--player",    default="",          help="Process one player by slug (e.g. rafael_nadal)")
    group.add_argument("--list",      action="store_true", help="List all player slugs and exit")

    parser.add_argument("--min_quality", choices=["medium", "high"], default=None,
                        help="Skip players below this grunt quality (use with --all)")
    parser.add_argument("--skip_grunts", action="store_true", help="Skip grunt download")
    parser.add_argument("--skip_voice",  action="store_true", help="Skip voice download")
    parser.add_argument("--output",  default=DEFAULT_OUTPUT, help="Root output directory")
    parser.add_argument("--dry_run", action="store_true",    help="Print plan without downloading")
    args = parser.parse_args()

    # --list
    if args.list:
        players = load_players()
        print(f"\n{len(players)} players in players.yaml:\n")
        for p in players:
            print(f"  {p['slug']:40s}  grunt_quality={p.get('grunt_quality','?')}")
        print()
        return

    # Select players
    if args.all:
        players = load_players(min_quality=args.min_quality)
    elif args.requested:
        with open(YAML_PATH) as f:
            data = yaml.safe_load(f)
        players = data.get("requested", [])
    elif args.player:
        p = get_player(args.player)
        if not p:
            print(f"Player '{args.player}' not found. Run --list to see available slugs.")
            return
        players = [p]
    else:
        parser.print_help()
        return

    print(f"{'[DRY RUN] ' if args.dry_run else ''}Collecting audio for {len(players)} player(s)")
    print(f"Output: {args.output}\n")

    for player in players:
        process_player(player, args.output,
                       skip_grunts=args.skip_grunts,
                       skip_voice=args.skip_voice,
                       dry_run=args.dry_run)

    if not args.dry_run:
        print("\n\nDone. Validate your dataset:")
        print(f"  python -m data.preprocess validate --data_dir {args.output}")


if __name__ == "__main__":
    main()
