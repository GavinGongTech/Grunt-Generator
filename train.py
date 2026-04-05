import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

"""
Training script for the Grunt CVAE.

Usage:
    python train.py                          # uses config.py defaults
    python train.py --data_dir data/players  # override data dir
    python train.py --resume checkpoints/epoch_50.pt

The training loop:
  1. Forward pass: (mel, spk_emb) → (recon_mel, μ, log_var)
  2. Loss: MSE reconstruction + β·KL
  3. Backward + optimizer step

Checkpoints are saved every `save_interval` epochs and whenever
validation loss improves.
"""
import argparse
import os
from pathlib import Path

import torch
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR

import config
from data.dataset import make_dataloaders
from models.grunt_vae import GruntCVAE


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_one_epoch(model, loader, optimizer, device, epoch):
    model.train()
    totals = {"total": 0.0, "recon": 0.0, "kl": 0.0}
    n = 0

    for mel, spk_emb, _ in loader:
        mel     = mel.to(device)        # (B, 1, n_mels, T)
        spk_emb = spk_emb.to(device)   # (B, spk_dim)

        recon, mu, log_var = model(mel, spk_emb)
        losses = GruntCVAE.loss(recon, mel, mu, log_var)

        optimizer.zero_grad()
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.train.grad_clip)
        optimizer.step()

        for k, v in losses.items():
            totals[k] += v.item()
        n += 1

    return {k: v / n for k, v in totals.items()}


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    totals = {"total": 0.0, "recon": 0.0, "kl": 0.0}
    n = 0

    for mel, spk_emb, _ in loader:
        mel     = mel.to(device)
        spk_emb = spk_emb.to(device)

        recon, mu, log_var = model(mel, spk_emb)
        losses = GruntCVAE.loss(recon, mel, mu, log_var)

        for k, v in losses.items():
            totals[k] += v.item()
        n += 1

    return {k: v / n for k, v in totals.items()}


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def save_checkpoint(model, optimizer, scheduler, epoch, val_loss, path):
    torch.save({
        "epoch":       epoch,
        "model":       model.state_dict(),
        "optimizer":   optimizer.state_dict(),
        "scheduler":   scheduler.state_dict(),
        "val_loss":    val_loss,
    }, path)
    print(f"  Saved checkpoint → {path}")


def load_checkpoint(path, model, optimizer, scheduler):
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    print(f"  Resumed from {path}  (epoch {ckpt['epoch']}, val_loss {ckpt['val_loss']:.4f})")
    return ckpt["epoch"], ckpt["val_loss"]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps"  if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")

    # Dataloaders
    train_loader, val_loader = make_dataloaders(
        data_dir    = args.data_dir,
        batch_size  = config.train.batch_size,
        num_workers = config.train.num_workers,
        val_fraction= config.train.val_split,
    )

    # Model
    model = GruntCVAE().to(device)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"GruntCVAE — {param_count:,} trainable parameters")

    optimizer = optim.Adam(model.parameters(), lr=config.train.learning_rate)
    scheduler = StepLR(optimizer,
                       step_size=config.train.lr_decay_step,
                       gamma=config.train.lr_decay_gamma)

    start_epoch = 0
    best_val_loss = float("inf")
    ckpt_dir = Path(config.train.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if args.resume:
        start_epoch, best_val_loss = load_checkpoint(args.resume, model, optimizer, scheduler)

    # Training
    for epoch in range(start_epoch + 1, config.train.epochs + 1):
        train_losses = train_one_epoch(model, train_loader, optimizer, device, epoch)
        val_losses   = evaluate(model, val_loader, device)
        scheduler.step()

        if epoch % config.train.log_interval == 0 or epoch == 1:
            lr = scheduler.get_last_lr()[0]
            print(
                f"Epoch {epoch:4d}/{config.train.epochs}"
                f"  train_total={train_losses['total']:.4f}"
                f"  train_recon={train_losses['recon']:.4f}"
                f"  train_kl={train_losses['kl']:.4f}"
                f"  val_total={val_losses['total']:.4f}"
                f"  lr={lr:.2e}"
            )

        # Save best
        if val_losses["total"] < best_val_loss:
            best_val_loss = val_losses["total"]
            save_checkpoint(model, optimizer, scheduler, epoch, best_val_loss,
                            ckpt_dir / "best.pt")

        # Periodic checkpoint
        if epoch % config.train.save_interval == 0:
            save_checkpoint(model, optimizer, scheduler, epoch, val_losses["total"],
                            ckpt_dir / f"epoch_{epoch:04d}.pt")

    print(f"\nTraining complete. Best val loss: {best_val_loss:.4f}")
    print(f"Best model saved to {ckpt_dir / 'best.pt'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the Grunt CVAE")
    parser.add_argument("--data_dir", default=config.train.data_dir)
    parser.add_argument("--resume",   default=config.train.resume)
    args = parser.parse_args()
    main(args)
