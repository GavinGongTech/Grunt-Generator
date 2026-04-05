import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

"""
Inference: given a voice clip, generate grunts.

Usage:
    # Generate N grunts from a voice file
    python inference.py --voice path/to/voice.wav --n 3

    # Generate from a whole folder of voices
    python inference.py --voice_dir path/to/voices/ --n 3

    # Control expressiveness (default 1.0; try 0.7–1.3)
    python inference.py --voice voice.wav --temperature 0.9

Outputs are saved to config.inference.output_dir as .wav files.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from resemblyzer import VoiceEncoder, preprocess_wav

import config
from models.grunt_vae import GruntCVAE
from models.vocoder import Vocoder
from data.audio_utils import save_audio


def load_model(checkpoint_path: str, device: torch.device) -> GruntCVAE:
    model = GruntCVAE().to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"Loaded model from {checkpoint_path}  (trained for {ckpt['epoch']} epochs)")
    return model


def embed_voice(voice_path: str, encoder: VoiceEncoder, device: torch.device) -> torch.Tensor:
    """Extract a speaker d-vector from a voice clip."""
    wav = preprocess_wav(voice_path)
    emb = encoder.embed_utterance(wav)          # (256,) numpy
    return torch.tensor(emb, dtype=torch.float32).unsqueeze(0).to(device)  # (1, 256)


def generate_grunts(
    voice_path: str,
    model: GruntCVAE,
    encoder: VoiceEncoder,
    vocoder: Vocoder,
    device: torch.device,
    output_dir: Path,
    n_samples: int = 3,
    temperature: float = 1.0,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(voice_path).stem

    spk_emb = embed_voice(voice_path, encoder, device)  # (1, 256)

    for i in range(n_samples):
        mel = model.generate(spk_emb, temperature=temperature)  # (1, 1, 80, 256)
        wavs = vocoder(mel)
        wav = wavs[0]

        out_path = output_dir / f"{stem}_grunt_{i+1:02d}.wav"
        save_audio(wav, str(out_path))
        print(f"  Saved → {out_path}")


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps"  if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")

    model   = load_model(args.checkpoint, device)
    encoder = VoiceEncoder()
    vocoder = Vocoder()
    out_dir = Path(args.output_dir)

    if args.voice:
        generate_grunts(args.voice, model, encoder, vocoder, device,
                        out_dir, args.n, args.temperature)

    elif args.voice_dir:
        voice_files = list(Path(args.voice_dir).glob("*.wav"))
        if not voice_files:
            print(f"No .wav files found in {args.voice_dir}")
            return
        for vf in voice_files:
            print(f"\nProcessing: {vf.name}")
            generate_grunts(str(vf), model, encoder, vocoder, device,
                            out_dir / vf.stem, args.n, args.temperature)
    else:
        print("Provide --voice or --voice_dir")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate grunts from a voice clip")
    parser.add_argument("--voice",       default="",  help="Path to a single voice .wav file")
    parser.add_argument("--voice_dir",   default="",  help="Path to directory of voice .wav files")
    parser.add_argument("--checkpoint",  default=config.inference.checkpoint)
    parser.add_argument("--output_dir",  default=config.inference.output_dir)
    parser.add_argument("--n",           type=int,   default=config.inference.num_samples)
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="Sampling temperature (0.7=conservative, 1.3=expressive)")
    args = parser.parse_args()
    main(args)
