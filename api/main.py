"""
Fashion Image Classifier — FastAPI backend.

Endpoints:
    POST /predict   — classify an uploaded clothing image
    GET  /health    — health check / model status
"""

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import PredictResponse, HealthResponse, Prediction
from api.utils import validate_image

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(name)s  %(message)s")
logger = logging.getLogger("fashion_api")

# ── Global model state ────────────────────────────────────────────────────────

classifier = None
MODEL_PATH = os.getenv("MODEL_PATH", "model/checkpoints/resnet18_fashion.pth")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once at startup."""
    global classifier
    if os.path.exists(MODEL_PATH):
        try:
            from model.inference import FashionClassifier
            classifier = FashionClassifier(MODEL_PATH)
            logger.info("Model loaded successfully ✓")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
    else:
        logger.warning(f"Model checkpoint not found at {MODEL_PATH}. Run model/train.py first.")
    yield
    classifier = None


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Fashion Image Classifier",
    description="Classifies clothing images into 10 Fashion-MNIST categories.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["Status"])
async def health():
    return HealthResponse(status="healthy", model_loaded=classifier is not None)


@app.post("/predict", response_model=PredictResponse, tags=["Inference"])
async def predict(file: UploadFile = File(..., description="Clothing image (JPEG/PNG)")):
    if classifier is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please train the model first by running: python -m model.train",
        )

    image_bytes = await validate_image(file)

    try:
        result = classifier.predict(image_bytes, top_k=3)
    except Exception as e:
        logger.error(f"Inference error: {e}")
        raise HTTPException(status_code=500, detail=f"Inference failed: {str(e)}")

    predictions = [
        Prediction(**{"class": p["class"], "confidence": p["confidence"]})
        for p in result["predictions"]
    ]

    logger.info(f"Prediction: {result['top_prediction']} ({result['confidence']:.1%})")

    return PredictResponse(
        predictions=predictions,
        top_prediction=result["top_prediction"],
        confidence=result["confidence"],
    )
