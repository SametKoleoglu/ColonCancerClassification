import os
import sys
from pathlib import Path
from typing import List

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from src.inference import load_model_from_checkpoint, predict_image


class HealthResponse(BaseModel):
    status: str
    device: str
    num_classes: int


class PredictionResult(BaseModel):
    label: str
    probability: float


class PredictResponse(BaseModel):
    predicted_label: str
    topk: List[PredictionResult]


def create_app() -> FastAPI:
    app = FastAPI(title="Colon Cancer Classification API", version="1.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path_str = os.getenv("MODEL_CHECKPOINT", "../models/best_model.pt")
    checkpoint_path = Path(checkpoint_path_str)
    try:
        model, class_names, image_size = load_model_from_checkpoint(str(checkpoint_path), device=device)
    except FileNotFoundError:
        model = None
        class_names = []
        image_size = 224
    app.state.model = model
    app.state.class_names = class_names
    app.state.image_size = image_size
    app.state.device = device

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        status = "ok" if app.state.model is not None else "model_not_loaded"
        return HealthResponse(status=status, device=str(app.state.device), num_classes=len(app.state.class_names))

    @app.post("/predict", response_model=PredictResponse)
    async def predict(file: UploadFile = File(...)) -> PredictResponse:
        if app.state.model is None:
            raise HTTPException(status_code=500, detail="Model yuklenemedi")
        content_type = file.content_type or ""
        if not content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="Gecersiz dosya tipi, sadece image kabul edilir")
        image_bytes = await file.read()
        if not image_bytes:
            raise HTTPException(status_code=400, detail="Bos dosya gonderildi")
        label, topk = predict_image(
            model=app.state.model,
            image_bytes=image_bytes,
            class_names=app.state.class_names,
            image_size=app.state.image_size,
            device=app.state.device,
        )
        probs = [PredictionResult(label=l, probability=float(p)) for l, p in topk]
        return PredictResponse(predicted_label=label, topk=probs)

    @app.get("/")
    async def root() -> JSONResponse:
        return JSONResponse({"message": "Colon Cancer Classification API", "docs": "/docs"})

    return app


app = create_app()
