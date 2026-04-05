"""
Shared audio processing utilities.
All mel spectrogram conversions use these functions to stay consistent
between training and inference.
"""
import numpy as np
import librosa
import soundfile as sf
import torch
import config


def load_audio(path: str, target_sr: int = None) -> np.ndarray:
    """Load audio in any format (wav, mp3, m4a, aac, flac, etc.), resample to target_sr, mono."""
    sr = target_sr or config.audio.sample_rate
    wav, _ = librosa.load(path, sr=sr, mono=True)
    return wav.astype(np.float32)


def wav_to_mel(wav: np.ndarray) -> np.ndarray:
    """Convert waveform → log mel spectrogram (n_mels × T)."""
    mel = librosa.feature.melspectrogram(
        y=wav,
        sr=config.audio.sample_rate,
        n_fft=config.audio.n_fft,
        hop_length=config.audio.hop_length,
        win_length=config.audio.win_length,
        n_mels=config.audio.n_mels,
        fmin=config.audio.fmin,
        fmax=config.audio.fmax,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    # Normalize to [-1, 1]
    log_mel = (log_mel + 40.0) / 40.0  # roughly maps [-80,0] → [-1,1]
    return log_mel.astype(np.float32)  # (n_mels, T)


def mel_to_wav_griffin_lim(mel: np.ndarray) -> np.ndarray:
    """
    Quick reconstruction via Griffin-Lim — useful for debugging.
    For production use the HiFi-GAN vocoder in models/vocoder.py.
    """
    # Undo normalization
    log_mel = mel * 40.0 - 40.0
    power = librosa.db_to_power(log_mel)
    wav = librosa.feature.inverse.mel_to_audio(
        power,
        sr=config.audio.sample_rate,
        n_fft=config.audio.n_fft,
        hop_length=config.audio.hop_length,
        win_length=config.audio.win_length,
        fmin=config.audio.fmin,
        fmax=config.audio.fmax,
        n_iter=60,
    )
    return wav


def pad_or_trim_mel(mel: np.ndarray, max_frames: int) -> np.ndarray:
    """Pad (with silence = -1) or trim a mel spectrogram to max_frames along time axis."""
    _, T = mel.shape
    if T >= max_frames:
        return mel[:, :max_frames]
    pad = np.full((mel.shape[0], max_frames - T), -1.0, dtype=np.float32)
    return np.concatenate([mel, pad], axis=1)


def save_audio(wav: np.ndarray, path: str):
    sf.write(path, wav, config.audio.sample_rate)
