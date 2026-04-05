"""
Conditional VAE (CVAE) for grunt generation.

Architecture:
    Encoder: (mel + speaker_emb) → (μ, σ)  — CNN over the mel spectrogram,
             speaker_emb injected via AdaIN at each conv block.
    Decoder: (z + speaker_emb)   → mel     — transposed CNN (mirror of encoder).

Speaker conditioning uses Adaptive Instance Normalization (AdaIN):
    AdaIN(x, γ, β) = γ * (x - mean(x)) / std(x) + β
    where γ, β are linear projections of the speaker embedding.
This lets the speaker identity modulate every layer rather than just
being concatenated at the input.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

import config


# ---------------------------------------------------------------------------
# AdaIN block
# ---------------------------------------------------------------------------

class AdaIN(nn.Module):
    """Adaptive Instance Normalization conditioned on a style vector."""

    def __init__(self, num_features: int, style_dim: int):
        super().__init__()
        self.norm = nn.InstanceNorm2d(num_features, affine=False)
        self.style_proj = nn.Linear(style_dim, num_features * 2)  # γ and β

    def forward(self, x: torch.Tensor, style: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)   style: (B, style_dim)
        gamma_beta = self.style_proj(style)           # (B, 2C)
        gamma, beta = gamma_beta.chunk(2, dim=1)      # each (B, C)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)     # (B, C, 1, 1)
        beta  = beta.unsqueeze(-1).unsqueeze(-1)
        return gamma * self.norm(x) + beta


# ---------------------------------------------------------------------------
# Encoder / Decoder building blocks
# ---------------------------------------------------------------------------

class EncoderBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, style_dim: int, stride: int = 2):
        super().__init__()
        self.conv   = nn.Conv2d(in_ch, out_ch, kernel_size=4, stride=stride, padding=1)
        self.adain  = AdaIN(out_ch, style_dim)
        self.act    = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x, style):
        return self.act(self.adain(self.conv(x), style))


class DecoderBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, style_dim: int, stride: int = 2, output_padding: int = 0):
        super().__init__()
        self.conv   = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=stride,
                                          padding=1, output_padding=output_padding)
        self.adain  = AdaIN(out_ch, style_dim)
        self.act    = nn.ReLU(inplace=True)

    def forward(self, x, style):
        return self.act(self.adain(self.conv(x), style))


# ---------------------------------------------------------------------------
# VAE Encoder
# ---------------------------------------------------------------------------

class GruntEncoder(nn.Module):
    """
    Maps (mel_spectrogram, speaker_emb) → (μ, log_var)
    Input mel shape: (B, 1, n_mels, max_frames) = (B, 1, 80, 256)
    """

    def __init__(self):
        super().__init__()
        spk = config.model.speaker_embed_dim
        lat = config.model.latent_dim

        # Progressive downsampling: 80×256 → 40×128 → 20×64 → 10×32 → 5×16
        self.blocks = nn.ModuleList([
            EncoderBlock(1,   128, spk),  # → (B, 128, 40, 128)
            EncoderBlock(128, 256, spk),  # → (B, 256, 20,  64)
            EncoderBlock(256, 512, spk),  # → (B, 512, 10,  32)
            EncoderBlock(512, 512, spk),  # → (B, 512,  5,  16)
        ])

        # Flatten → latent projections
        self._flat_dim = 512 * 5 * 16
        self.fc_mu      = nn.Linear(self._flat_dim, lat)
        self.fc_log_var = nn.Linear(self._flat_dim, lat)

    def forward(self, mel: torch.Tensor, spk_emb: torch.Tensor):
        x = mel
        for block in self.blocks:
            x = block(x, spk_emb)
        x = x.flatten(1)                     # (B, flat_dim)
        mu      = self.fc_mu(x)
        log_var = self.fc_log_var(x)
        return mu, log_var


# ---------------------------------------------------------------------------
# VAE Decoder
# ---------------------------------------------------------------------------

class GruntDecoder(nn.Module):
    """
    Maps (z, speaker_emb) → mel_spectrogram
    Output shape: (B, 1, 80, 256)
    """

    def __init__(self):
        super().__init__()
        spk = config.model.speaker_embed_dim
        lat = config.model.latent_dim

        self._init_shape = (512, 5, 16)
        flat_dim = 512 * 5 * 16
        self.fc_expand = nn.Linear(lat + spk, flat_dim)

        # Mirror of encoder
        self.blocks = nn.ModuleList([
            DecoderBlock(512, 512, spk),   # → (B, 512, 10,  32)
            DecoderBlock(512, 256, spk),   # → (B, 256, 20,  64)
            DecoderBlock(256, 128, spk),   # → (B, 128, 40, 128)
            DecoderBlock(128,  64, spk),   # → (B,  64, 80, 256)
        ])

        # Final projection back to mel (1 channel), tanh → [-1, 1]
        self.out_conv = nn.Conv2d(64, 1, kernel_size=3, padding=1)

    def forward(self, z: torch.Tensor, spk_emb: torch.Tensor) -> torch.Tensor:
        # Concatenate z and speaker embedding before expanding
        x = torch.cat([z, spk_emb], dim=1)       # (B, lat+spk)
        x = F.relu(self.fc_expand(x))             # (B, flat_dim)
        x = x.view(-1, *self._init_shape)         # (B, 512, 5, 16)

        for block in self.blocks:
            x = block(x, spk_emb)

        return torch.tanh(self.out_conv(x))       # (B, 1, 80, 256)


# ---------------------------------------------------------------------------
# Full CVAE
# ---------------------------------------------------------------------------

class GruntCVAE(nn.Module):
    """
    Conditional VAE for grunt generation conditioned on speaker identity.

    Training:
        loss = reconstruction_loss + kl_weight * KL_divergence

    Inference:
        z ~ N(0, I);  mel = decoder(z, speaker_emb)
    """

    def __init__(self):
        super().__init__()
        self.encoder = GruntEncoder()
        self.decoder = GruntDecoder()

    # ------------------------------------------------------------------
    # Core VAE operations
    # ------------------------------------------------------------------

    def reparameterize(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        """Sample z = μ + ε·σ  where ε ~ N(0,I).  Gradient flows through μ and σ."""
        if self.training:
            std = torch.exp(0.5 * log_var)
            eps = torch.randn_like(std)
            return mu + eps * std
        else:
            return mu  # deterministic during eval (take the mode)

    def forward(self, mel: torch.Tensor, spk_emb: torch.Tensor):
        """
        Returns:
            recon  : reconstructed mel  (B, 1, n_mels, T)
            mu     : encoder mean       (B, latent_dim)
            log_var: encoder log-var    (B, latent_dim)
        """
        mu, log_var = self.encoder(mel, spk_emb)
        z = self.reparameterize(mu, log_var)
        recon = self.decoder(z, spk_emb)
        return recon, mu, log_var

    def generate(self, spk_emb: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
        """
        Sample a grunt given a speaker embedding.
        temperature > 1 → more diverse/expressive
        temperature < 1 → more conservative
        """
        self.eval()
        with torch.no_grad():
            z = torch.randn(spk_emb.size(0), config.model.latent_dim,
                            device=spk_emb.device) * temperature
            mel = self.decoder(z, spk_emb)
        return mel  # (B, 1, n_mels, T)

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------

    @staticmethod
    def loss(recon: torch.Tensor, target: torch.Tensor,
             mu: torch.Tensor, log_var: torch.Tensor,
             kl_weight: float = None) -> dict:
        """
        ELBO loss = MSE reconstruction + β·KL
        Returns a dict with 'total', 'recon', 'kl' for logging.
        """
        if kl_weight is None:
            kl_weight = config.model.kl_weight

        # Reconstruction — MSE on mel frames
        recon_loss = F.mse_loss(recon, target, reduction="mean")

        # KL divergence  D_KL(N(μ,σ²) || N(0,1))
        kl_loss = -0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())

        total = recon_loss + kl_weight * kl_loss

        return {"total": total, "recon": recon_loss, "kl": kl_loss}
