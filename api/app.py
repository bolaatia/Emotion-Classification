"""FastAPI backend for emotion classification.

Run from the project root:  uvicorn api.app:app --reload
Swagger UI:                 http://127.0.0.1:8000/docs
Put every trained model in its own folder:  models/<model_name>/
"""
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODELS_DIR = Path(os.getenv("MODELS_DIR", Path(__file__).resolve().parent.parent / "models"))
BEST_MODEL = os.getenv("BEST_MODEL", "bert_base")  # folder name of your best model
MAX_LENGTH = 128  # same value used in training
models = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load all models once at startup
    for folder in sorted(MODELS_DIR.glob("*")):
        if (folder / "config.json").exists():
            tokenizer = AutoTokenizer.from_pretrained(folder)
            model = AutoModelForSequenceClassification.from_pretrained(folder).eval()
            models[folder.name] = (tokenizer, model)
    if not models:
        raise RuntimeError(f"No models found in {MODELS_DIR}")
    if BEST_MODEL and BEST_MODEL not in models:
        raise RuntimeError(f"BEST_MODEL '{BEST_MODEL}' not found. Available: {list(models)}")
    yield
    models.clear()


app = FastAPI(title="Emotion Detection API", lifespan=lifespan)


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000, examples=["i am so happy today"])
    model: Optional[str] = Field(None, examples=[None], description="Model name from /models")


def default_model():
    return BEST_MODEL or next(iter(models))


@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": len(models)}


@app.get("/models")
def list_models():
    return {"models": list(models), "default": default_model()}


@app.post("/predict")
def predict(request: PredictRequest):
    if not request.text.strip():
        raise HTTPException(status_code=422, detail="Text must not be empty.")
    name = request.model or default_model()
    if name not in models:
        raise HTTPException(status_code=404, detail=f"Unknown model '{name}'. Available: {list(models)}")
    tokenizer, model = models[name]
    inputs = tokenizer(request.text, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
    with torch.no_grad():
        probs = model(**inputs).logits.softmax(dim=-1)[0]
    best = int(probs.argmax())
    return {
        "model": name,
        "label": model.config.id2label[best],
        "confidence": round(float(probs[best]), 4),
        "scores": {model.config.id2label[i]: round(float(p), 4) for i, p in enumerate(probs)},
    }
