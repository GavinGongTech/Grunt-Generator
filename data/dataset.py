"""
Dataset for the Grunt Emulator.

Expected directory layout:
    data/players/
        federer/
            grunts/   *.wav  (isolated grunt clips)
            voice/    *.wav  (speaking clips — interviews, press conf, etc.)
        nadal/
            grunts/
            voice/
        ...

The dataset returns (mel_grunt, speaker_embedding) pairs.
Speaker embeddings are computed once at init and cached.
"""
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset
from resemblyzer import VoiceEncoder, preprocess_wav

import config
from data.audio_utils import load_audio, wav_to_mel, pad_or_trim_mel


class GruntDataset(Dataset):
    """
    Returns:
        mel   : torch.Tensor  (1, n_mels, max_grunt_frames)  — the grunt spectrogram
        spk_emb: torch.Tensor (speaker_embed_dim,)           — d-vector for the player
        player_id: int                                        — integer label (for logging)
    """

    def __init__(self, data_dir: str, split: str = "train", val_fraction: float = 0.1, seed: int = 42):
        self.data_dir = Path(data_dir)
        self.split = split

        # Build speaker encoder once — shared across all samples
        print("Loading resemblyzer speaker encoder...")
        self.encoder = VoiceEncoder()

        self.samples: List[Tuple[Path, torch.Tensor, int]] = []  # (grunt_path, spk_emb, player_id)
        self.player_names: List[str] = []

        self._build_index(val_fraction, seed)

    # ------------------------------------------------------------------
    # Index building
    # ------------------------------------------------------------------

    def _build_index(self, val_fraction: float, seed: int):
        player_dirs = sorted([p for p in self.data_dir.iterdir() if p.is_dir()])
        if not player_dirs:
            raise FileNotFoundError(f"No player directories found under {self.data_dir}")

        self.player_names = [p.name for p in player_dirs]
        all_samples = []

        for player_id, player_dir in enumerate(player_dirs):
            grunt_dir = player_dir / "grunts"
            voice_dir = player_dir / "voice"

            grunt_files = list(grunt_dir.glob("*.wav")) if grunt_dir.exists() else []
            voice_files = list(voice_dir.glob("*.wav")) if voice_dir.exists() else []

            if not grunt_files:
                print(f"[warn] No grunt files for player {player_dir.name}, skipping.")
                continue
            if not voice_files:
                print(f"[warn] No voice files for player {player_dir.name}, skipping.")
                continue

            spk_emb = self._compute_speaker_embedding(voice_files)
            for gf in grunt_files:
                all_samples.append((gf, spk_emb, player_id))

        # Deterministic train/val split
        rng = random.Random(seed)
        rng.shuffle(all_samples)
        n_val = max(1, int(len(all_samples) * val_fraction))

        if self.split == "val":
            self.samples = all_samples[:n_val]
        else:
            self.samples = all_samples[n_val:]

        print(f"[{self.split}] {len(self.samples)} grunt samples from {len(self.player_names)} players.")

    def _compute_speaker_embedding(self, voice_files: List[Path]) -> torch.Tensor:
        """
        Average d-vectors across all voice clips for the player.
        resemblyzer's preprocess_wav handles resampling and trimming.
        """
        embeddings = []
        for vf in voice_files:
            try:
                wav = preprocess_wav(str(vf))
                emb = self.encoder.embed_utterance(wav)
                embeddings.append(emb)
            except Exception as e:
                print(f"[warn] Could not embed {vf}: {e}")

        if not embeddings:
            # Return zero embedding as fallback
            return torch.zeros(config.model.speaker_embed_dim)

        avg_emb = np.mean(embeddings, axis=0)
        return torch.tensor(avg_emb, dtype=torch.float32)

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        grunt_path, spk_emb, player_id = self.samples[idx]

        # Load grunt → mel
        wav = load_audio(str(grunt_path))
        mel = wav_to_mel(wav)  # (n_mels, T)
        mel = pad_or_trim_mel(mel, config.audio.max_grunt_frames)  # (n_mels, max_frames)
        mel_tensor = torch.tensor(mel).unsqueeze(0)  # (1, n_mels, max_frames)

        return mel_tensor, spk_emb, player_id


def make_dataloaders(data_dir: str, batch_size: int, num_workers: int, val_fraction: float = 0.1):
    """Convenience factory — returns (train_loader, val_loader)."""
    from torch.utils.data import DataLoader

    train_ds = GruntDataset(data_dir, split="train", val_fraction=val_fraction)
    val_ds   = GruntDataset(data_dir, split="val",   val_fraction=val_fraction)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader
