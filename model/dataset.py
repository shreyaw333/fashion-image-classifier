"""
Fashion-MNIST dataset loading and preprocessing utilities.
"""

import torchvision.transforms as transforms
from torchvision.datasets import FashionMNIST
from torch.utils.data import DataLoader


# ── Transforms ────────────────────────────────────────────────────────────────

def get_train_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=3),   # 1 → 3 channels for ResNet
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def get_val_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


# ── Data loaders ──────────────────────────────────────────────────────────────

def get_dataloaders(data_dir: str = "./data", batch_size: int = 64, num_workers: int = 2):
    """
    Download (if needed) and return train/test DataLoaders for Fashion-MNIST.
    """
    train_dataset = FashionMNIST(
        root=data_dir,
        train=True,
        download=True,
        transform=get_train_transform(),
    )
    test_dataset = FashionMNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=get_val_transform(),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, test_loader
