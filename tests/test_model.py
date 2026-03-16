"""
Model architecture and inference tests.

Run with:  pytest tests/test_model.py -v
"""

import io
import pytest
import torch
from PIL import Image

from model.model import get_model, CLASS_NAMES, NUM_CLASSES
from model.dataset import get_val_transform


# ── Architecture ──────────────────────────────────────────────────────────────

def test_model_output_shape():
    model = get_model(pretrained=False)
    model.eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, NUM_CLASSES)


def test_num_classes():
    assert NUM_CLASSES == 10
    assert len(CLASS_NAMES) == 10


def test_class_names_complete():
    expected = {"T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
                "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"}
    assert set(CLASS_NAMES) == expected


# ── Transform ─────────────────────────────────────────────────────────────────

def test_val_transform_output_shape():
    transform = get_val_transform()
    img = Image.new("RGB", (100, 100), color=(100, 100, 100))
    tensor = transform(img)
    assert tensor.shape == (3, 224, 224)


def test_val_transform_normalised():
    """Pixel values should not all be in [0, 1] after ImageNet normalisation."""
    transform = get_val_transform()
    img = Image.new("RGB", (28, 28), color=(200, 200, 200))
    tensor = transform(img)
    # After normalisation the values should extend beyond simple [0,1]
    assert tensor.min().item() < 0.5


# ── Inference ─────────────────────────────────────────────────────────────────

def test_softmax_sums_to_one():
    model = get_model(pretrained=False)
    model.eval()
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)
    assert abs(probs.sum().item() - 1.0) < 1e-5


def make_image_bytes():
    img = Image.new("RGB", (64, 64), color=(150, 150, 150))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.skipif(not __import__("os").path.exists("model/checkpoints/resnet18_fashion.pth"),
                    reason="Checkpoint not found — run model/train.py first")
def test_inference_end_to_end():
    import torch
    from model.inference import FashionClassifier

    clf = FashionClassifier("model/checkpoints/resnet18_fashion.pth")
    result = clf.predict(make_image_bytes(), top_k=3)

    assert "predictions" in result
    assert "top_prediction" in result
    assert "confidence" in result
    assert len(result["predictions"]) == 3
    assert result["top_prediction"] in CLASS_NAMES
    total = sum(p["confidence"] for p in result["predictions"])
    assert total <= 1.0 + 1e-4
