"""
Two-stage grunt clip filter.

Stage 1 — Sound type filter (CLAP via HuggingFace transformers):
    Uses LAION's CLAP model (zero-shot audio classification) to score
    each clip on "a tennis player grunting" vs negative labels like
    "crowd noise", "ball bounce", "commentator speaking".
    Clips below the grunt probability threshold are moved to rejected/.

Stage 2 — Speaker identity filter (resemblyzer):
    Compares each surviving clip's speaker embedding against the player's
    known voice embedding (from data/players/{slug}/voice/).
    Clips whose cosine similarity is below the threshold are moved to rejected/.
    This removes opponent grunts.

No new installs needed — uses transformers (already installed) + resemblyzer.

Usage:
    # Filter all players
    python -m data.filter_grunts --all

    # Filter one player
    python -m data.filter_grunts --player rafael_nadal

    # Adjust thresholds (lower = keep more, higher = stricter)
    python -m data.filter_grunts --all --clap_threshold 0.4 --speaker_threshold 0.65

    # Dry run — report what would be rejected without moving files
    python -m data.filter_grunts --all --dry_run

    # Skip CLAP (only speaker filter) — faster
    python -m data.filter_grunts --all --skip_clap
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import shutil
from pathlib import Path

import numpy as np
import torch
import librosa
from resemblyzer import VoiceEncoder, preprocess_wav

# CLAP labels — grunt probability = sum of grunt label softmax scores
GRUNT_LABELS = [
    "a tennis player grunting",
    "a human grunt or vocalization",
    "an athlete making effort sounds",
]
NEGATIVE_LABELS = [
    "tennis ball bouncing on court",
    "crowd cheering at a sports event",
    "sports commentator speaking",
    "umpire calling score",
    "audience applause",
    "ambient background noise",
    "silence",
]
ALL_LABELS = GRUNT_LABELS + NEGATIVE_LABELS


# ---------------------------------------------------------------------------
# Stage 1: CLAP (HuggingFace transformers — no msclap needed)
# ---------------------------------------------------------------------------

_clap_model = None
_clap_processor = None

def get_clap():
    global _clap_model, _clap_processor
    if _clap_model is None:
        from transformers import ClapModel, ClapProcessor
        print("Loading LAION CLAP model (downloads ~900 MB on first run)...")
        _clap_model     = ClapModel.from_pretrained("laion/clap-htsat-unfused")
        _clap_processor = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")
        _clap_model.eval()
        print("CLAP loaded.")
    return _clap_model, _clap_processor


def clap_grunt_score(wav_path: str) -> float:
    """
    Zero-shot classification: returns probability (0–1) that the clip
    is a grunt. Uses softmax over all GRUNT_LABELS + NEGATIVE_LABELS.
    """
    model, processor = get_clap()

    # Load audio at 48 kHz (CLAP's expected rate)
    wav_np, _ = librosa.load(wav_path, sr=48000, mono=True)

    inputs = processor(
        text=ALL_LABELS,
        audios=wav_np,
        return_tensors="pt",
        padding=True,
        sampling_rate=48000,
    )

    with torch.no_grad():
        outputs = model(**inputs)

    # logits_per_audio shape: (1, num_labels)
    logits = outputs.logits_per_audio[0].float().numpy()
    exp_l  = np.exp(logits - logits.max())
    probs  = exp_l / exp_l.sum()

    grunt_score = probs[:len(GRUNT_LABELS)].sum()
    return float(grunt_score)


# ---------------------------------------------------------------------------
# Stage 2: Speaker identity (resemblyzer)
# ---------------------------------------------------------------------------

_encoder = None

def get_encoder():
    global _encoder
    if _encoder is None:
        _encoder = VoiceEncoder()
    return _encoder


def compute_voice_embedding(voice_dir: Path) -> np.ndarray | None:
    """Average resemblyzer d-vector across all voice clips."""
    encoder = get_encoder()
    embeddings = []
    for vf in sorted(voice_dir.glob("*.wav")):
        try:
            wav = preprocess_wav(str(vf))
            embeddings.append(encoder.embed_utterance(wav))
        except Exception:
            pass
    return np.mean(embeddings, axis=0) if embeddings else None


def speaker_similarity(grunt_path: str, voice_emb: np.ndarray) -> float:
    """Cosine similarity between grunt clip speaker embedding and player voice embedding."""
    encoder = get_encoder()
    try:
        wav = preprocess_wav(grunt_path)
        emb = encoder.embed_utterance(wav)
    except Exception:
        return 0.0
    return float(np.dot(emb, voice_emb) / (np.linalg.norm(emb) * np.linalg.norm(voice_emb) + 1e-8))


# ---------------------------------------------------------------------------
# Per-player filter
# ---------------------------------------------------------------------------

def filter_player(
    player_dir: Path,
    clap_threshold: float,
    speaker_threshold: float,
    skip_clap: bool,
    skip_speaker: bool,
    dry_run: bool,
):
    slug = player_dir.name
    grunt_dir  = player_dir / "grunts"
    voice_dir  = player_dir / "voice"
    reject_dir = player_dir / "rejected"

    grunt_files = sorted(grunt_dir.glob("*.wav"))
    if not grunt_files:
        print(f"  [{slug}] No grunt files, skipping.")
        return

    print(f"\n[{slug}] Filtering {len(grunt_files)} clips...")

    # Precompute voice embedding for speaker stage
    voice_emb = None
    if not skip_speaker:
        if voice_dir.exists():
            voice_emb = compute_voice_embedding(voice_dir)
        if voice_emb is None:
            print(f"  [warn] No usable voice clips — skipping speaker filter for {slug}")
            skip_speaker = True

    if not dry_run:
        reject_dir.mkdir(exist_ok=True)

    kept = rejected_clap = rejected_speaker = 0

    for i, gf in enumerate(grunt_files):
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(grunt_files)} processed...")

        reject_reason = None

        # Stage 1: CLAP
        if not skip_clap:
            try:
                score = clap_grunt_score(str(gf))
                if score < clap_threshold:
                    reject_reason = f"clap={score:.2f}"
                    rejected_clap += 1
            except Exception as e:
                print(f"  [warn] CLAP failed on {gf.name}: {e}")

        # Stage 2: Speaker (only if passed Stage 1)
        if reject_reason is None and not skip_speaker:
            sim = speaker_similarity(str(gf), voice_emb)
            if sim < speaker_threshold:
                reject_reason = f"speaker_sim={sim:.2f}"
                rejected_speaker += 1

        if reject_reason:
            if dry_run:
                print(f"    would reject {gf.name}: {reject_reason}")
            else:
                shutil.move(str(gf), str(reject_dir / gf.name))
        else:
            kept += 1

    total = len(grunt_files)
    print(f"  Result: kept={kept}  rejected_clap={rejected_clap}  rejected_speaker={rejected_speaker}  total={total}")
    if not dry_run:
        print(f"  Rejected clips → {reject_dir}/ (review before deleting)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Filter grunt clips: sound type + speaker identity")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--all",    action="store_true")
    group.add_argument("--player", default="", help="Player slug e.g. rafael_nadal")

    parser.add_argument("--data_dir",          default="data/players")
    parser.add_argument("--clap_threshold",    type=float, default=0.08,
                        help="Min CLAP grunt probability (0–1). Default 0.08 — only drops clear non-vocalizations")
    parser.add_argument("--speaker_threshold", type=float, default=0.0,
                        help="Min cosine similarity to player voice (0–1). Default 0.0 (disabled) — resemblyzer is not reliable on grunts")
    parser.add_argument("--skip_clap",    action="store_true", help="Skip Stage 1")
    parser.add_argument("--skip_speaker", action="store_true", help="Skip Stage 2")
    parser.add_argument("--dry_run",      action="store_true", help="Report without moving files")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if args.all:
        player_dirs = sorted(p for p in data_dir.iterdir() if p.is_dir())
    else:
        player_dirs = [data_dir / args.player]

    for player_dir in player_dirs:
        if not player_dir.exists():
            print(f"[error] {player_dir} not found")
            continue
        filter_player(
            player_dir,
            clap_threshold    = args.clap_threshold,
            speaker_threshold = args.speaker_threshold,
            skip_clap         = args.skip_clap,
            skip_speaker      = args.skip_speaker,
            dry_run           = args.dry_run,
        )

    print("\nDone. Validate with:")
    print(f"  python -m data.preprocess validate --data_dir {args.data_dir}")


if __name__ == "__main__":
    main()
