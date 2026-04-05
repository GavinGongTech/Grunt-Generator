"""
Week 1: Zero-shot grunt conversion using kNN-VC.

kNN-VC (https://github.com/bshall/knn-vc) requires NO training.
It works by:
  1. Extracting WavLM features from source audio (your voice)
  2. Finding the k nearest neighbors in a "matching set" (reference grunts)
  3. Replacing source features with matched grunt features
  4. Synthesizing audio with HiFi-GAN

This script converts a spoken voice clip into a grunt using a reference
player's grunt bank as the matching set.

Setup (one-time):
    git clone https://github.com/bshall/knn-vc
    cd knn-vc && pip install -r requirements.txt

Usage:
    python knn_vc_zeroshot.py \
        --voice    my_voice.wav \
        --grunts   data/players/federer/grunts \
        --out      outputs/zeroshot \
        --topk     4

    # Try multiple players' grunt banks
    python knn_vc_zeroshot.py \
        --voice  my_voice.wav \
        --grunts data/players/nadal/grunts \
        --out    outputs/zeroshot_nadal \
        --topk   4
"""
import argparse
import sys
from pathlib import Path

import torch
import torchaudio

from data.audio_utils import save_audio


def load_knn_vc(device: torch.device):
    """
    Load the pretrained kNN-VC model via torchhub.
    First run downloads ~1.5 GB of WavLM + HiFi-GAN weights.
    """
    print("Loading kNN-VC (downloads on first run)...")
    knnvc = torch.hub.load(
        "bshall/knn-vc",
        "knn_vc",
        prematched=True,   # use the pre-matched WavLM variant (recommended)
        trust_repo=True,
        pretrained=True,
        device=device,
    )
    return knnvc


def load_wav_22k(path: str, device: torch.device) -> torch.Tensor:
    """Load audio and resample to 16 kHz (kNN-VC's expected rate)."""
    wav, sr = torchaudio.load(path)
    if wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)  # stereo → mono
    if sr != 16000:
        wav = torchaudio.functional.resample(wav, sr, 16000)
    return wav.to(device)  # (1, T)


def build_matching_set(grunt_dir: str, knnvc, device: torch.device) -> torch.Tensor:
    """
    Extract WavLM features for all grunt clips and stack them
    into the matching set that kNN-VC searches against.
    """
    grunt_paths = list(Path(grunt_dir).glob("*.wav"))
    if not grunt_paths:
        raise FileNotFoundError(f"No .wav files found in {grunt_dir}")

    print(f"Building matching set from {len(grunt_paths)} grunt clips...")
    features = []
    for gp in grunt_paths:
        wav = load_wav_22k(str(gp), device)
        feats = knnvc.get_features(wav)  # (T_frames, feat_dim)
        features.append(feats)

    matching_set = torch.cat(features, dim=0)  # (total_frames, feat_dim)
    print(f"  Matching set shape: {matching_set.shape}")
    return matching_set


def convert(voice_path: str, grunt_dir: str, output_dir: str,
            topk: int = 4, device: torch.device = None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else
                              "mps"  if torch.backends.mps.is_available() else "cpu")

    knnvc = load_knn_vc(device)

    # Source: speaker's voice
    source_wav = load_wav_22k(voice_path, device)

    # Build matching set from grunt clips
    matching_set = build_matching_set(grunt_dir, knnvc, device)

    # Convert: source features → nearest grunt features → waveform
    print(f"Converting with topk={topk}...")
    out_wav = knnvc.match(source_wav, matching_set, topk=topk)  # (1, T)
    out_wav = out_wav.squeeze().cpu().numpy()

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    stem = Path(voice_path).stem
    grunt_stem = Path(grunt_dir).parent.name  # e.g. "federer"
    out_path = str(Path(output_dir) / f"{stem}_as_{grunt_stem}_topk{topk}.wav")

    # kNN-VC outputs at 16 kHz
    import soundfile as sf
    sf.write(out_path, out_wav, 16000)
    print(f"Saved → {out_path}")
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Zero-shot grunt conversion with kNN-VC")
    parser.add_argument("--voice",  required=True, help="Input voice .wav file")
    parser.add_argument("--grunts", required=True, help="Directory of reference grunt .wav files")
    parser.add_argument("--out",    default="outputs/zeroshot", help="Output directory")
    parser.add_argument("--topk",   type=int, default=4, help="kNN neighbors to average (try 2–8)")
    parser.add_argument("--device", default="", help="Force device: cuda / mps / cpu")
    args = parser.parse_args()

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else
                              "mps"  if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")

    convert(args.voice, args.grunts, args.out, args.topk, device)


if __name__ == "__main__":
    main()
