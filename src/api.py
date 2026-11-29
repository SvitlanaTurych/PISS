"""REST API: /health, /model-info, /predict."""
import io
import json
import os
import time
from pathlib import Path
from typing import Annotated

import soundfile as sf
import torch
import torchaudio
from fastapi import FastAPI, File, HTTPException, UploadFile

from src.data import SR, waveform_to_features
from src.model import SmallCNN, count_params

MODEL_PATH = Path(os.getenv("MODEL_PATH", "artifacts/model.pt"))
ART = MODEL_PATH.parent

# модель завантажується один раз при старті сервісу
LABELS = json.loads((ART / "labels.json").read_text())
METRICS = {}
if (ART / "metrics.json").exists():
    METRICS = json.loads((ART / "metrics.json").read_text())
MODEL_VERSION = os.getenv("MODEL_VERSION", METRICS.get("model_version", "unknown"))

model = SmallCNN(len(LABELS))
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()

app = FastAPI(title="Speech Commands API", version=MODEL_VERSION)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/model-info")
def model_info():
    return {
        "architecture": "SmallCNN (3x Conv-BN-ReLU-Pool + GAP + FC), Mel-spectrogram input",
        "classes": LABELS,
        "num_parameters": count_params(model),
        "model_size_kb": round(MODEL_PATH.stat().st_size / 1024, 1),
        "accuracy": METRICS.get("accuracy"),  # у відсотках
        "model_version": MODEL_VERSION,
    }


@app.post("/predict")
def predict(file: Annotated[UploadFile, File()]):
    data = file.file.read()
    if not data:
        raise HTTPException(400, "Порожній файл")
    try:
        audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except Exception:  # noqa: BLE001 - будь-яка помилка декодування = 400
        raise HTTPException(400, "Не вдалося прочитати аудіо (потрібен коректний WAV)")

    # latency: лише препроцесинг + інференс
    t0 = time.perf_counter()
    w = torch.from_numpy(audio.T).mean(0, keepdim=True)
    if sr != SR:
        w = torchaudio.functional.resample(w, sr, SR)
    with torch.inference_mode():
        probs = torch.softmax(model(waveform_to_features(w).unsqueeze(0)), 1)[0]
    latency_ms = (time.perf_counter() - t0) * 1000

    i = int(probs.argmax())
    return {
        "label": LABELS[i],
        "confidence": round(float(probs[i]), 4),
        "probabilities": {c: round(float(p), 4) for c, p in zip(LABELS, probs)},
        "latency_ms": round(latency_ms, 2),
        "model_version": MODEL_VERSION,
    }
