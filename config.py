"""
Central configuration for the Grunt Emulator system.
All hyperparameters and paths live here.
"""
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class AudioConfig:
    sample_rate: int = 22050
    n_fft: int = 1024
    hop_length: int = 256
    win_length: int = 1024
    n_mels: int = 80
    fmin: float = 0.0
    fmax: float = 8000.0
    # Grunts are typically 0.2–3 seconds; we pad/trim to a fixed length
    max_grunt_frames: int = 256   # ~3 sec at hop=256, sr=22050
    min_grunt_duration: float = 0.1  # seconds


@dataclass
class ModelConfig:
    # Speaker encoder (resemblyzer output dim is fixed at 256)
    speaker_embed_dim: int = 256

    # VAE latent space
    latent_dim: int = 128

    # Encoder CNN channels
    encoder_channels: list = field(default_factory=lambda: [80, 256, 512, 512])
    encoder_kernel: int = 4
    encoder_stride: int = 2

    # Decoder channels (reverse of encoder)
    decoder_hidden: int = 512

    # Beta for beta-VAE (higher = more disentangled, lower = better reconstruction)
    kl_weight: float = 0.005


@dataclass
class TrainConfig:
    data_dir: str = "data/players"      # root: data/players/{player_name}/{grunts,voice}/
    output_dir: str = "outputs"
    checkpoint_dir: str = "checkpoints"

    batch_size: int = 16
    num_workers: int = 4
    epochs: int = 200
    learning_rate: float = 1e-4
    lr_decay_step: int = 50
    lr_decay_gamma: float = 0.5
    grad_clip: float = 1.0

    # Validation split fraction
    val_split: float = 0.1

    # Log/save every N epochs
    log_interval: int = 10
    save_interval: int = 25

    # Resume from checkpoint
    resume: str = ""  # path to checkpoint file


@dataclass
class InferenceConfig:
    checkpoint: str = "checkpoints/best.pt"
    output_dir: str = "outputs/generated"
    # Number of grunt samples to generate per input voice
    num_samples: int = 3


# Single global config object — import this everywhere
audio = AudioConfig()
model = ModelConfig()
train = TrainConfig()
inference = InferenceConfig()
