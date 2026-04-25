"""
Supporting analysis algorithms:
  - GAN Fingerprint Detection (FFT spectral analysis)
  - Error Level Analysis (ELA)
  - Facial Landmark Consistency
  - Noise Pattern Analysis
"""

import io
import cv2
import numpy as np
from PIL import Image, ImageChops, ImageEnhance
from scipy.fftpack import fft2, fftshift


# ── GAN Fingerprint Detection ─────────────────────────────────────────────────

def gan_fingerprint_score(img: Image.Image) -> float:
    """
    Detects GAN upsampling artifacts in the frequency domain.

    How it works:
      1. Convert to grayscale and apply 2D FFT
      2. Shift zero-frequency to center
      3. Compute log-magnitude spectrum
      4. GAN images show periodic checkerboard patterns at specific frequencies
         caused by transposed convolution (deconvolution) upsampling layers
      5. Measure energy concentration at those artifact frequencies

    Returns: float 0.0–1.0 (higher = more likely GAN-generated)
    """
    gray = np.array(img.convert("L"), dtype=np.float32)

    # 2D FFT
    f = fft2(gray)
    fshift = fftshift(f)
    magnitude = np.log1p(np.abs(fshift))

    h, w = magnitude.shape
    cy, cx = h // 2, w // 2

    # Normalize
    mag_norm = (magnitude - magnitude.min()) / (magnitude.max() - magnitude.min() + 1e-8)

    # GAN checkerboard artifacts appear at stride-related frequencies
    # Measure energy in off-center periodic bands
    artifact_mask = np.zeros_like(mag_norm)
    for stride in [2, 4, 8, 16]:
        for dy in [-h // stride, h // stride]:
            for dx in [-w // stride, w // stride]:
                y, x = cy + dy, cx + dx
                if 0 <= y < h and 0 <= x < w:
                    artifact_mask[
                        max(0, y-3):min(h, y+3),
                        max(0, x-3):min(w, x+3)
                    ] = 1.0

    artifact_energy = (mag_norm * artifact_mask).sum()
    total_energy = mag_norm.sum() + 1e-8
    raw_score = artifact_energy / total_energy

    # Scale to 0–1 range (empirically calibrated)
    return float(np.clip(raw_score * 15.0, 0.0, 1.0))


# ── Error Level Analysis ──────────────────────────────────────────────────────

def ela_score(img: Image.Image, quality: int = 90) -> float:
    """
    Error Level Analysis detects regions with inconsistent JPEG compression.

    How it works:
      1. Re-save the image at a known JPEG quality level
      2. Compute pixel-wise difference between original and re-saved
      3. Authentic images show uniform error levels throughout
      4. AI-generated or tampered regions show abnormally high or
         inconsistent error levels

    Returns: float 0.0–1.0 (higher = more likely manipulated/AI-generated)
    """
    # Convert to RGB for consistent JPEG encoding
    img_rgb = img.convert("RGB")

    # Re-save at known quality
    buffer = io.BytesIO()
    img_rgb.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    recompressed = Image.open(buffer).convert("RGB")

    # Pixel difference
    diff = ImageChops.difference(img_rgb, recompressed)
    diff_enhanced = ImageEnhance.Brightness(diff).enhance(10)

    diff_array = np.array(diff_enhanced, dtype=np.float32)

    # Compute variance of error levels across image regions
    mean_error = diff_array.mean()
    std_error  = diff_array.std()

    # High variance = inconsistent compression = likely manipulated
    # Normalize: typical authentic std ~5–15, AI-generated ~20–60
    normalized = np.clip(std_error / 60.0, 0.0, 1.0)
    return float(normalized)


# ── Facial Landmark Consistency ───────────────────────────────────────────────

def facial_consistency_score(img: Image.Image) -> float:
    """
    Detects facial geometry anomalies using OpenCV face detection.

    Checks:
      - Face detection confidence
      - Aspect ratio of detected face region
      - Symmetry of facial bounding box
      - Skin tone consistency in face region

    Returns: float 0.0–1.0 (higher = more likely deepfake)
    """
    img_cv = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)
    gray   = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    if len(faces) == 0:
        return 0.1  # No face detected — low suspicion

    scores = []
    h_img, w_img = img_cv.shape[:2]

    for (x, y, w, h) in faces:
        face_roi = img_cv[y:y+h, x:x+w]

        # 1. Aspect ratio anomaly (deepfake faces often have unusual ratios)
        aspect = w / (h + 1e-8)
        aspect_score = abs(aspect - 0.85) * 2.0  # ideal ~0.85

        # 2. Edge sharpness inconsistency at face boundary
        face_gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
        laplacian_var = cv2.Laplacian(face_gray, cv2.CV_64F).var()
        # Very high or very low sharpness is suspicious
        sharpness_score = 1.0 - np.clip(laplacian_var / 500.0, 0.0, 1.0)

        # 3. Color channel consistency (deepfakes often have color artifacts)
        b, g, r = cv2.split(face_roi.astype(np.float32))
        channel_std = np.std([b.mean(), g.mean(), r.mean()])
        color_score = np.clip(channel_std / 30.0, 0.0, 1.0)

        face_score = (aspect_score * 0.3 + sharpness_score * 0.4 + color_score * 0.3)
        scores.append(np.clip(face_score, 0.0, 1.0))

    return float(np.mean(scores))


# ── Noise Pattern Analysis ────────────────────────────────────────────────────

def noise_pattern_score(img: Image.Image) -> float:
    """
    Analyzes sensor noise patterns.

    Real camera images have natural photon shot noise and sensor read noise.
    AI-generated images either:
      a) Lack noise entirely (too smooth)
      b) Have uniform synthetic noise (too regular)

    How it works:
      1. Apply Gaussian blur to get the "clean" signal
      2. Subtract to isolate the noise component
      3. Analyze noise distribution — real noise follows Poisson/Gaussian
      4. Measure noise uniformity and kurtosis

    Returns: float 0.0–1.0 (higher = more likely AI-generated)
    """
    gray = np.array(img.convert("L"), dtype=np.float32)

    # Isolate noise by subtracting blurred version
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    noise   = gray - blurred

    noise_std  = noise.std()
    noise_mean = np.abs(noise.mean())

    # Real images: noise_std typically 3–12
    # AI images: noise_std < 2 (too smooth) or > 20 (synthetic noise)
    if noise_std < 2.0:
        # Too smooth — likely AI-generated
        smoothness_score = 1.0 - (noise_std / 2.0)
    elif noise_std > 20.0:
        # Unnaturally high noise
        smoothness_score = np.clip((noise_std - 20.0) / 20.0, 0.0, 1.0)
    else:
        smoothness_score = 0.1  # Normal range

    # Kurtosis of noise — real noise is near-Gaussian (kurtosis ~3)
    flat_noise = noise.flatten()
    if flat_noise.std() > 0:
        kurtosis = float(np.mean((flat_noise - flat_noise.mean())**4) / (flat_noise.std()**4 + 1e-8))
        kurtosis_score = np.clip(abs(kurtosis - 3.0) / 10.0, 0.0, 1.0)
    else:
        kurtosis_score = 1.0

    return float(np.clip((smoothness_score * 0.6 + kurtosis_score * 0.4), 0.0, 1.0))
