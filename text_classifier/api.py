"""FastAPI application for serving a locally fine-tuned classifier."""

import os
from functools import lru_cache

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer


MODEL_DIR = os.getenv("MODEL_DIR", "artifacts/distilbert")
MAX_TEXT_LENGTH = 2_000

app = FastAPI(title="IMDb Sentiment Classifier", version="1.0.0")


class PredictionRequest(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT_LENGTH)


class PredictionResponse(BaseModel):
    label: str
    confidence: float
    probabilities: dict[str, float]


@lru_cache(maxsize=1)
def load_model():
    if not os.path.isdir(MODEL_DIR):
        raise RuntimeError(
            f"Model not found at {MODEL_DIR!r}. Run `python -m text_classifier.train` first."
        )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()
    return tokenizer, model


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    try:
        tokenizer, model = load_model()
    except (OSError, RuntimeError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    inputs = tokenizer(
        request.text,
        return_tensors="pt",
        truncation=True,
        max_length=256,
    )
    with torch.inference_mode():
        probabilities = torch.softmax(model(**inputs).logits[0], dim=-1)

    scores = probabilities.tolist()
    id2label = model.config.id2label
    label_scores = {
        id2label[index].lower(): float(score)
        for index, score in enumerate(scores)
    }
    best_index = int(probabilities.argmax().item())
    return PredictionResponse(
        label=id2label[best_index].lower(),
        confidence=float(scores[best_index]),
        probabilities=label_scores,
    )
