"""
Vocoder wrapper — converts log-mel spectrograms → waveforms.

Uses Microsoft SpeechT5 HiFi-GAN via HuggingFace transformers.
No torchaudio dependency. Downloads ~50 MB on first run.
Falls back to Griffin-Lim if unavailable.
"""
import torch
import numpy as np

import config


class Vocoder:
    def __init__(self):
        self._model = None

    def _load(self):
        if self._model is not None:
            return
        try:
            from transformers import SpeechT5HifiGan
            print("Loading SpeechT5 HiFi-GAN vocoder (downloads ~50 MB on first run)...")
            self._model = SpeechT5HifiGan.from_pretrained("microsoft/speecht5_hifigan")
            self._model.eval()
            print("HiFi-GAN loaded.")
        except Exception as e:
            print(f"[warn] HiFi-GAN unavailable ({e}) — using Griffin-Lim fallback.")
            self._model = "griffin_lim"

    def __call__(self, mel: torch.Tensor) -> list:
        """
        mel: (B, 1, n_mels, T) or (B, n_mels, T) normalized to [-1, 1]
        Returns: list of numpy waveforms, one per batch item.
        """
        if mel.dim() == 4:
            mel = mel.squeeze(1)  # (B, n_mels, T)

        self._load()

        if self._model == "griffin_lim":
            from data.audio_utils import mel_to_wav_griffin_lim
            return [mel_to_wav_griffin_lim(mel[i].cpu().numpy()) for i in range(mel.size(0))]

        # SpeechT5 HiFi-GAN expects (B, T, n_mels) in log-mel scale
        mel_db = mel * 40.0 - 40.0          # [-1,1] → dB  (B, n_mels, T)
        mel_input = mel_db.permute(0, 2, 1).cpu()  # (B, T, n_mels)

        with torch.no_grad():
            wavs = self._model(mel_input)   # (B, T_audio)

        return [wavs[i].cpu().numpy() for i in range(wavs.size(0))]
