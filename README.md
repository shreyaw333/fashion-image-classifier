# 👗 Fashion Image Classifier

> Real-time clothing classification powered by **PyTorch ResNet18** · served via **FastAPI** · displayed in **React**

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1-red?logo=pytorch)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104-green?logo=fastapi)
![React](https://img.shields.io/badge/React-18-61dafb?logo=react)
![Docker](https://img.shields.io/badge/Docker-ready-blue?logo=docker)
![Accuracy](https://img.shields.io/badge/Accuracy-90%25%2B-brightgreen)

---

## Overview

Upload any clothing photo and get instant predictions across **10 fashion categories** — T-shirts, trousers, dresses, coats, shoes, bags, and more.

The system uses a **ResNet18** convolutional network fine-tuned on **Fashion-MNIST** (70,000 images), achieving **90%+ test accuracy**. A FastAPI backend serves predictions in real time, and a polished React UI visualises confidence scores for the top 3 predictions.

---

## Demo

```
[Upload image] → POST /predict → Top-3 predictions with confidence bars
```

| Category    | Emoji | Category    | Emoji |
|-------------|-------|-------------|-------|
| T-shirt/top | 👕    | Sandal      | 👡    |
| Trouser     | 👖    | Shirt       | 👔    |
| Pullover    | 🧥    | Sneaker     | 👟    |
| Dress       | 👗    | Bag         | 👜    |
| Coat        | 🧣    | Ankle boot  | 🥾    |

---

## Tech Stack

| Layer     | Technology                            |
|-----------|---------------------------------------|
| Model     | PyTorch 2.1 · torchvision ResNet18    |
| Backend   | FastAPI 0.104 · Uvicorn · Pydantic    |
| Frontend  | React 18 · Axios                      |
| Dev/Ops   | Docker · Docker Compose · pytest      |
| Data      | Fashion-MNIST (Zalando, MIT License)  |

---

## Quick Start

### Option A — Docker Compose (recommended)

```bash
# 1. Clone
git clone https://github.com/<you>/fashion-image-classifier.git
cd fashion-image-classifier

# 2. Train the model (one-time, ~10-15 min on CPU)
pip install -r requirements.txt
python -m model.train

# 3. Launch everything
docker-compose up --build
```

Open **http://localhost:3000** in your browser.

---

### Option B — Local development

**Backend:**
```bash
pip install -r requirements.txt

# Train
python -m model.train

# Serve
uvicorn api.main:app --reload --port 8000
```

**Frontend (separate terminal):**
```bash
cd frontend
npm install
npm start          # http://localhost:3000
```

---

## Project Structure

```
fashion-image-classifier/
├── model/
│   ├── model.py          # ResNet18 architecture
│   ├── dataset.py        # Data loading & augmentation
│   ├── train.py          # Training loop
│   ├── inference.py      # Prediction wrapper
│   └── checkpoints/      # Saved weights (.gitignored)
├── api/
│   ├── main.py           # FastAPI app & endpoints
│   ├── schemas.py        # Pydantic response models
│   └── utils.py          # Validation helpers
├── frontend/
│   └── src/
│       ├── App.js
│       ├── components/   # Header, ImageUpload, PredictionResults
│       └── services/     # Axios API client
├── tests/
│   ├── test_api.py       # Endpoint tests (pytest)
│   └── test_model.py     # Architecture & inference tests
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## API Reference

### `POST /predict`

Upload a clothing image and receive class predictions.

**Request:** `multipart/form-data` with field `file` (JPEG, PNG, WEBP — max 10 MB)

**Response:**
```json
{
  "predictions": [
    { "class": "T-shirt/top", "confidence": 0.8923 },
    { "class": "Shirt",       "confidence": 0.0721 },
    { "class": "Pullover",    "confidence": 0.0312 }
  ],
  "top_prediction": "T-shirt/top",
  "confidence": 0.8923
}
```

**cURL example:**
```bash
curl -X POST http://localhost:8000/predict \
  -F "file=@my_shirt.jpg"
```

---

### `GET /health`

```json
{ "status": "healthy", "model_loaded": true }
```

---

## Model Details

| Attribute       | Value                                      |
|-----------------|--------------------------------------------|
| Architecture    | ResNet18 (ImageNet pretrained, fine-tuned) |
| Dataset         | Fashion-MNIST — 60K train / 10K test       |
| Input size      | 224×224 px, 3-channel (grayscale→RGB)      |
| Optimizer       | Adam (lr=1e-3, backbone unfrozen at ep 4)  |
| Loss            | CrossEntropyLoss                           |
| Scheduler       | CosineAnnealingLR                          |
| Epochs          | 10                                         |
| Batch size      | 64                                         |
| Test accuracy   | **≥ 90%**                                  |

**Training strategy:** The backbone is frozen for the first 3 epochs (only the classification head trains). Weights are unfrozen from epoch 4 with a 5× reduced learning rate, allowing full fine-tuning without destroying pretrained features.

---

## Running Tests

```bash
pip install -r requirements.txt
pytest tests/ -v
```

Tests cover:
- API endpoint contracts (health, predict, error cases)
- Model output shape validation
- Transform pipeline checks
- Softmax probability sanity checks
- End-to-end inference (skipped if checkpoint not present)

---

## Deployment

### Hugging Face Spaces (free)
Push to a Hugging Face Space with a `Dockerfile` — ideal for ML demos.

### Railway / Render (free tier)
Connect the GitHub repo and point to the `Dockerfile`. Add `MODEL_PATH` as an environment variable and upload weights as a release artifact or use Git LFS.

### Vercel (frontend only)
```bash
cd frontend && npm run build
vercel --prod
```
Set `REACT_APP_API_URL` to your deployed backend URL.

---

## Development Notes

- **No GPU required** — trains in ~15 min on CPU, ~3 min on GPU
- The model checkpoint is gitignored (large file). Train locally or download from releases
- CORS is pre-configured for `localhost:3000` — update `api/main.py` for production origins

---

## License

MIT — see [LICENSE](LICENSE)

---

*Built with ❤️ using PyTorch · FastAPI · React*
