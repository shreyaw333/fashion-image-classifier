"""
Fashion-MNIST ResNet18 Model Architecture
"""

import torch
import torch.nn as nn
import torchvision.models as models


CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]

NUM_CLASSES = len(CLASS_NAMES)


def get_model(pretrained: bool = True) -> nn.Module:
    """
    Load ResNet18 and adapt it for Fashion-MNIST classification.

    Fashion-MNIST is grayscale (1 channel) and 28x28px, but we resize
    to 224x224 and replicate channels so we can use ImageNet weights.
    """
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)

    # Replace the final fully connected layer for 10 classes
    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(num_features, NUM_CLASSES),
    )

    return model


def load_model(checkpoint_path: str, device: torch.device) -> nn.Module:
    """Load a trained model from a checkpoint file."""
    model = get_model(pretrained=False)
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Handle both raw state_dict and wrapped checkpoint
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.to(device)
    model.eval()
    return model
