"""
Deepfake Detection AI Service — FastAPI
========================================
Runs in two modes:
  1. FULL mode  — EfficientNet-B4 CNN + Bidirectional LSTM (requires torch + timm)
  2. LITE mode  — GAN Fingerprint + ELA + Facial + Noise (no torch required)

The Spring Boot backend automatically falls back to heuristic scoring if this
service is unreachable, so the full app works even without PyTorch installed.

Run:
  uvicorn main:app --host 0.0.0.0 --port 8000 --reload
"""

import io
import os
import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from analysis import (
    gan_fingerprint_score,
    ela_score,
    facial_consistency_score,
    noise_pattern_score,
)

# ── Try loading PyTorch models (optional) ─────────────────────────────────────
TORCH_AVAILABLE = False
cnn_model  = None
lstm_model = None
transform  = None

try:
    import torch
    import timm
    from torchvision import transforms
    from models import EfficientNetClassifier, CnnLstmClassifier

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[AI Service] PyTorch available. Device: {device}")

    cnn_model = EfficientNetClassifier(pretrained=True).to(device)
    cnn_model.eval()

    lstm_model = CnnLstmClassifier(pretrained_cnn=True).to(device)
    lstm_model.eval()

    CNN_WEIGHTS  = "weights/efficientnet_b4_deepfake.pth"
    LSTM_WEIGHTS = "weights/cnn_lstm_deepfake.pth"

    if os.path.exists(CNN_WEIGHTS):
        cnn_model.load_state_dict(torch.load(CNN_WEIGHTS, map_location=device))
        print(f"[AI Service] Loaded CNN weights: {CNN_WEIGHTS}")
    else:
        print("[AI Service] No fine-tuned CNN weights found — using ImageNet pretrained")

    if os.path.exists(LSTM_WEIGHTS):
        lstm_model.load_state_dict(torch.load(LSTM_WEIGHTS, map_location=device))
        print(f"[AI Service] Loaded LSTM weights: {LSTM_WEIGHTS}")
    else:
        print("[AI Service] No fine-tuned LSTM weights found — using pretrained CNN backbone")

    transform = transforms.Compose([
        transforms.Resize((380, 380)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    TORCH_AVAILABLE = True
    print("[AI Service] Running in FULL mode (CNN + LSTM)")

except ImportError:
    print("[AI Service] PyTorch/timm not installed — running in LITE mode (signal analysis only)")
except Exception as e:
    print(f"[AI Service] Model load error: {e} — running in LITE mode")

# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Deepfake Detection AI Service",
    description="CNN + LSTM deepfake detection for images and videos",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

VIDEO_FRAME_COUNT = 16
VIDEO_FRAME_SIZE  = (224, 224)


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {
        "status": "UP",
        "mode": "FULL (CNN+LSTM)" if TORCH_AVAILABLE else "LITE (signal analysis)",
        "torch": TORCH_AVAILABLE
    }


@app.post("/analyze")
async def analyze(
    file: UploadFile = File(...),
    media_type: str  = Form("IMAGE")
):
    data = await file.read()

    if media_type.upper() == "VIDEO":
        return await _analyze_video(data)
    else:
        return await _analyze_image(data)


# ── Image Analysis ────────────────────────────────────────────────────────────

async def _analyze_image(data: bytes) -> dict:
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Cannot read image: {e}")

    # Supporting signal algorithms (always available)
    gan_s    = gan_fingerprint_score(img)
    ela_s    = ela_score(img)
    facial_s = facial_consistency_score(img)
    noise_s  = noise_pattern_score(img)

    # CNN score — use model if available, else derive from signals
    if TORCH_AVAILABLE:
        cnn_s = _run_cnn(img)
    else:
        # Weighted estimate from signal algorithms
        cnn_s = float(np.clip(gan_s * 0.35 + ela_s * 0.30 + facial_s * 0.20 + noise_s * 0.15, 0, 1))

    return {
        "cnn_score":    round(cnn_s,    4),
        "lstm_score":   0.0,
        "gan_score":    round(gan_s,    4),
        "ela_score":    round(ela_s,    4),
        "facial_score": round(facial_s, 4),
        "noise_score":  round(noise_s,  4),
    }


# ── Video Analysis ────────────────────────────────────────────────────────────

async def _analyze_video(data: bytes) -> dict:
    frames = _extract_frames(data, num_frames=VIDEO_FRAME_COUNT)

    if len(frames) == 0:
        raise HTTPException(status_code=400, detail="Could not extract frames from video.")

    pil_frames = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in frames]
    mid_frame  = pil_frames[len(pil_frames) // 2]

    # Supporting signals on middle frame
    gan_s    = gan_fingerprint_score(mid_frame)
    ela_s    = ela_score(mid_frame)
    facial_s = facial_consistency_score(mid_frame)
    noise_s  = noise_pattern_score(mid_frame)

    if TORCH_AVAILABLE:
        cnn_scores = [_run_cnn(f) for f in pil_frames]
        cnn_s      = float(np.mean(cnn_scores))
        lstm_s     = _run_lstm(pil_frames)
    else:
        cnn_s  = float(np.clip(gan_s * 0.35 + ela_s * 0.30 + facial_s * 0.20 + noise_s * 0.15, 0, 1))
        # Temporal score: measure frame-to-frame signal variance as proxy
        frame_scores = []
        for f in pil_frames:
            g = gan_fingerprint_score(f)
            frame_scores.append(g)
        temporal_variance = float(np.std(frame_scores))
        lstm_s = float(np.clip(cnn_s * 0.6 + temporal_variance * 2.0, 0, 1))

    return {
        "cnn_score":    round(cnn_s,    4),
        "lstm_score":   round(lstm_s,   4),
        "gan_score":    round(gan_s,    4),
        "ela_score":    round(ela_s,    4),
        "facial_score": round(facial_s, 4),
        "noise_score":  round(noise_s,  4),
    }


# ── Model Inference (PyTorch) ─────────────────────────────────────────────────

def _run_cnn(img: Image.Image) -> float:
    tensor = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        score = cnn_model(tensor)
    return float(score.item())


def _run_lstm(frames: list) -> float:
    frame_transform = transforms.Compose([
        transforms.Resize(VIDEO_FRAME_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    tensors = [frame_transform(f) for f in frames]
    seq = torch.stack(tensors).unsqueeze(0).to(device)
    with torch.no_grad():
        score = lstm_model(seq)
    return float(score.item())


# ── Frame Extraction ──────────────────────────────────────────────────────────

def _extract_frames(video_data: bytes, num_frames: int = 16) -> list:
    tmp_path = os.path.join(os.environ.get("TEMP", "/tmp"), "upload_video.mp4")
    with open(tmp_path, "wb") as f:
        f.write(video_data)

    cap = cv2.VideoCapture(tmp_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total == 0:
        cap.release()
        return []

    indices = np.linspace(0, total - 1, num_frames, dtype=int)
    frames  = []

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if ret:
            frames.append(cv2.resize(frame, VIDEO_FRAME_SIZE))

    cap.release()
    return frames
