"""
Inference utilities — used by the FastAPI backend.
"""

from __future__ import annotations

import io
from typing import List, Dict

import torch
import torch.nn.functional as F
from PIL import Image

from model.model import CLASS_NAMES, load_model
from model.dataset import get_val_transform


class FashionClassifier:
    """Singleton-style wrapper that loads the model once and runs predictions."""

    def __init__(self, checkpoint_path: str):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = load_model(checkpoint_path, self.device)
        self.transform = get_val_transform()
        self.class_names = CLASS_NAMES
        print(f"Model loaded from {checkpoint_path} on {self.device}")

    def predict(self, image_bytes: bytes, top_k: int = 3) -> Dict:
        """
        Run inference on raw image bytes.

        Returns:
            {
                "predictions": [{"class": str, "confidence": float}, ...],
                "top_prediction": str,
                "confidence": float,
            }
        """
        # Decode image
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)
            probs = F.softmax(logits, dim=1)[0]

        top_probs, top_indices = probs.topk(top_k)

        predictions: List[Dict] = [
            {
                "class": self.class_names[idx.item()],
                "confidence": round(prob.item(), 4),
            }
            for prob, idx in zip(top_probs, top_indices)
        ]

        return {
            "predictions": predictions,
            "top_prediction": predictions[0]["class"],
            "confidence": predictions[0]["confidence"],
        }
