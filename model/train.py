"""
Training script for Fashion-MNIST ResNet18 classifier.

Usage:
    python -m model.train                        # default settings
    python -m model.train --epochs 15 --lr 5e-4  # custom hyperparams
"""

import argparse
import os
import time
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

from model.model import get_model, CLASS_NAMES
from model.dataset import get_dataloaders


# ── Helpers ───────────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = correct = total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += images.size(0)

    return running_loss / total, 100.0 * correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = correct = total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += images.size(0)

    return running_loss / total, 100.0 * correct / total


# ── Main ──────────────────────────────────────────────────────────────────────

def train(
    data_dir: str = "./data",
    checkpoint_dir: str = "./model/checkpoints",
    epochs: int = 10,
    batch_size: int = 64,
    lr: float = 1e-3,
    num_workers: int = 2,
):
    os.makedirs(checkpoint_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    # Data
    train_loader, test_loader = get_dataloaders(data_dir, batch_size, num_workers)
    print(f"Train batches: {len(train_loader)} | Test batches: {len(test_loader)}")

    # Model
    model = get_model(pretrained=True).to(device)

    # Freeze backbone for first 3 epochs (fine-tuning strategy)
    for name, param in model.named_parameters():
        if "fc" not in name:
            param.requires_grad = False

    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = 0.0
    checkpoint_path = os.path.join(checkpoint_dir, "resnet18_fashion.pth")

    print(f"\n{'Epoch':>6}  {'Train Loss':>10}  {'Train Acc':>10}  {'Val Loss':>10}  {'Val Acc':>10}  {'Time':>6}")
    print("-" * 65)

    for epoch in range(1, epochs + 1):
        # Unfreeze all layers after epoch 3
        if epoch == 4:
            for param in model.parameters():
                param.requires_grad = True
            optimizer = Adam(model.parameters(), lr=lr / 5)
            scheduler = CosineAnnealingLR(optimizer, T_max=epochs - 3)
            print("  [Unfreezing all layers]")

        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, test_loader, criterion, device)
        scheduler.step()
        elapsed = time.time() - t0

        print(f"{epoch:>6}  {train_loss:>10.4f}  {train_acc:>9.2f}%  {val_loss:>10.4f}  {val_acc:>9.2f}%  {elapsed:>5.0f}s")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_acc": val_acc,
                    "classes": CLASS_NAMES,
                },
                checkpoint_path,
            )
            print(f"  ✓ New best model saved ({val_acc:.2f}%)")

    print(f"\nTraining complete. Best accuracy: {best_acc:.2f}%")
    print(f"Model saved to: {checkpoint_path}")
    return best_acc


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Fashion-MNIST ResNet18")
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--checkpoint-dir", default="./model/checkpoints")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    train(
        data_dir=args.data_dir,
        checkpoint_dir=args.checkpoint_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        num_workers=args.num_workers,
    )
