# DeepFake Detector — CNN + LSTM

Media deepfake detection using **EfficientNet-B4 CNN** (spatial) + **Bidirectional LSTM** (temporal).

## Architecture

```
React (port 3000)  →  Spring Boot (port 8080)  →  Python FastAPI (port 8000)
```

## Detection Models

| Model | Type | Purpose |
|---|---|---|
| EfficientNet-B4 | CNN (Deep Learning) | Spatial artifact detection per frame |
| CNN → Bidirectional LSTM | DL Sequence Model | Temporal inconsistency in video |
| GAN Fingerprint (FFT) | Signal Processing | Frequency-domain GAN artifacts |
| Error Level Analysis | Image Forensics | JPEG compression inconsistency |
| Facial Landmark | Computer Vision | Geometric face anomalies |
| Noise Pattern | Statistical Analysis | Sensor noise distribution |

## Ensemble Weights

**Image:** CNN(40%) + GAN(20%) + ELA(15%) + Facial(15%) + Noise(10%)

**Video:** CNN(30%) + LSTM(30%) + GAN(15%) + ELA(10%) + Facial(10%) + Noise(5%)

---

## Setup & Run

### 1. Python AI Service

```bash
cd ai-service
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

> Fine-tune weights: place `efficientnet_b4_deepfake.pth` and `cnn_lstm_deepfake.pth`
> in `ai-service/weights/`. Without them, ImageNet pretrained weights are used.

### 2. Spring Boot Backend

```bash
cd backend
./mvnw spring-boot:run
```

Runs on http://localhost:8080

### 3. React Frontend

```bash
cd frontend
npm install
npm start
```

Runs on http://localhost:3000

---

## Training Datasets

- [FaceForensics++](https://github.com/ondyari/FaceForensics)
- [DFDC — Deepfake Detection Challenge](https://ai.facebook.com/datasets/dfdc/)
- [Celeb-DF v2](https://github.com/yuezunli/celeb-deepfakeforensics)
- [CIFAKE](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images)

## API Endpoints

| Method | URL | Description |
|---|---|---|
| POST | /api/v1/detect | Upload image/video for analysis |
| GET | /api/v1/history | All past results |
| GET | /api/v1/stats | Aggregate statistics |
| DELETE | /api/v1/history/{id} | Delete a record |
| GET | /api/v1/health | Health check |
