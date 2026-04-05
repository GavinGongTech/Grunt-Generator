"""
Data preparation utilities.

1. Grunt segmentation — splits a long match recording into individual grunts
   using energy-based VAD (voice activity detection).

2. Folder organizer — converts a flat dump of files into the expected layout:
       data/players/{player_name}/{grunts,voice}/

Usage:
    # Segment a match recording
    python -m data.preprocess segment \
        --input recordings/federer_wimbledon.wav \
        --player federer \
        --output data/players

    # Validate the data directory
    python -m data.preprocess validate --data_dir data/players
"""
import argparse
from pathlib import Path

import librosa

import config
from data.audio_utils import load_audio, save_audio


# ---------------------------------------------------------------------------
# Grunt segmentation via energy VAD
# ---------------------------------------------------------------------------

def segment_grunts(
    input_path: str,
    player_name: str,
    output_dir: str,
    min_duration: float = 0.15,
    max_duration: float = 4.0,
    frame_length: int = 1024,
    hop_length: int = 256,
    top_db: float = 30.0,
) -> int:
    """
    Splits a long audio file into individual grunt clips using librosa's
    effects.split (energy-based silence removal).

    Returns the number of grunt clips saved.
    """
    sr = config.audio.sample_rate
    wav = load_audio(input_path, target_sr=sr)

    # librosa.effects.split returns (start, end) sample indices for non-silent intervals
    intervals = librosa.effects.split(wav, top_db=top_db,
                                      frame_length=frame_length,
                                      hop_length=hop_length)

    grunt_dir = Path(output_dir) / player_name / "grunts"
    grunt_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    for start, end in intervals:
        duration = (end - start) / sr
        if duration < min_duration or duration > max_duration:
            continue

        clip = wav[start:end]
        out_path = grunt_dir / f"grunt_{saved:04d}.wav"
        save_audio(clip, str(out_path))
        saved += 1

    print(f"  [{player_name}] Saved {saved} grunt clips to {grunt_dir}")
    return saved


# ---------------------------------------------------------------------------
# Data directory validator
# ---------------------------------------------------------------------------

def validate_data_dir(data_dir: str):
    root = Path(data_dir)
    if not root.exists():
        print(f"[ERROR] {root} does not exist.")
        return

    print(f"\nValidating {root} ...\n")
    players = sorted([p for p in root.iterdir() if p.is_dir()])

    if not players:
        print("[ERROR] No player directories found.")
        return

    for p in players:
        grunts = list((p / "grunts").glob("*.wav")) if (p / "grunts").exists() else []
        voices = list((p / "voice").glob("*.wav"))  if (p / "voice").exists()  else []

        status = "OK" if grunts and voices else "WARN"
        print(f"  [{status}] {p.name:20s}  grunts={len(grunts):3d}  voice={len(voices):3d}")

    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd")

    seg = sub.add_parser("segment", help="Segment a recording into grunt clips")
    seg.add_argument("--input",   required=True, help="Path to long audio file")
    seg.add_argument("--player",  required=True, help="Player name (used as folder)")
    seg.add_argument("--output",  default="data/players", help="Root output directory")
    seg.add_argument("--top_db",  type=float, default=30.0, help="Silence threshold (dB)")

    val = sub.add_parser("validate", help="Validate the data directory layout")
    val.add_argument("--data_dir", default="data/players")

    args = parser.parse_args()

    if args.cmd == "segment":
        segment_grunts(args.input, args.player, args.output, top_db=args.top_db)
    elif args.cmd == "validate":
        validate_data_dir(args.data_dir)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
