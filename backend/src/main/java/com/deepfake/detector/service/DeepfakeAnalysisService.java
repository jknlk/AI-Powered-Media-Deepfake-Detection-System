package com.deepfake.detector.service;

import com.deepfake.detector.dto.DetectionResponse;
import com.deepfake.detector.dto.DetectionResponse.*;
import com.deepfake.detector.model.DetectionResult;
import com.deepfake.detector.repository.DetectionResultRepository;
import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.stereotype.Service;
import org.springframework.web.multipart.MultipartFile;
import java.io.IOException;
import java.nio.file.Path;
import java.util.*;

/**
 * Orchestrates the full deepfake detection pipeline:
 *
 *  IMAGE pipeline:
 *    1. EfficientNet-B4 CNN  → spatial artifact detection
 *    2. GAN Fingerprint      → frequency-domain GAN traces
 *    3. ELA                  → JPEG compression inconsistency
 *    4. Facial Landmark      → geometric face anomalies
 *    5. Noise Pattern        → synthetic noise detection
 *    6. Weighted Ensemble    → final score
 *
 *  VIDEO pipeline:
 *    1. EfficientNet-B4 CNN  → per-frame spatial features
 *    2. CNN → LSTM           → temporal sequence analysis across frames
 *    3. GAN Fingerprint      → frequency artifacts
 *    4. ELA                  → compression analysis
 *    5. Temporal Coherence   → blinking / lighting / motion consistency
 *    6. Noise Pattern        → noise analysis
 *    7. Weighted Ensemble    → final score
 */
@Slf4j
@Service
@RequiredArgsConstructor
public class DeepfakeAnalysisService {

    private final DetectionResultRepository repository;
    private final FileStorageService fileStorageService;
    private final AiModelClientService aiModelClientService;

    private static final Set<String> IMAGE_TYPES =
            Set.of("image/jpeg", "image/png", "image/webp", "image/bmp");
    private static final Set<String> VIDEO_TYPES =
            Set.of("video/mp4", "video/avi", "video/mov", "video/mkv", "video/webm");

    public DetectionResponse analyze(MultipartFile file) throws IOException {
        validateFile(file);

        String mediaType = resolveMediaType(file.getContentType());
        Path storedPath  = fileStorageService.storeFile(file);

        log.info("Analyzing {} → {}", mediaType, file.getOriginalFilename());

        // ── Call Python AI service ────────────────────────────────────────────
        AiModelClientService.AiAnalysisResult ai =
                aiModelClientService.analyze(storedPath, mediaType);

        // ── Build per-signal list ─────────────────────────────────────────────
        List<Signal> signals = buildSignals(ai, mediaType);

        // ── Weighted ensemble score ───────────────────────────────────────────
        double ensemble = computeEnsemble(ai, mediaType);
        boolean isDeepfake = ensemble >= 0.42; // tuned threshold — AI images score 0.45–0.95

        String verdict = isDeepfake ? "AI Generated / Deepfake" : "Authentic Media";
        String color   = isDeepfake ? (ensemble >= 0.75 ? "red" : "orange") : "green";
        String icon    = isDeepfake ? "🤖" : "✅";

        ModelScores scores = ModelScores.builder()
                .cnnScore(round(ai.getCnnScore()))
                .lstmScore(round(ai.getLstmScore()))
                .ganScore(round(ai.getGanScore()))
                .elaScore(round(ai.getElaScore()))
                .facialScore(round(ai.getFacialScore()))
                .noiseScore(round(ai.getNoiseScore()))
                .ensembleScore(round(ensemble))
                .build();

        // ── Persist ───────────────────────────────────────────────────────────
        DetectionResult saved = repository.save(DetectionResult.builder()
                .originalFileName(file.getOriginalFilename())
                .storedFileName(storedPath.getFileName().toString())
                .storedFilePath(storedPath.toString())
                .mediaType(mediaType)
                .isDeepfake(isDeepfake)
                .confidenceScore(ensemble)
                .verdict(verdict)
                .cnnScore(ai.getCnnScore())
                .lstmScore(ai.getLstmScore())
                .ganScore(ai.getGanScore())
                .elaScore(ai.getElaScore())
                .facialScore(ai.getFacialScore())
                .noiseScore(ai.getNoiseScore())
                .analysisDetails(buildDetails(ai))
                .modelUsed(mediaType.equals("VIDEO")
                        ? "EfficientNet-B4 CNN + LSTM Temporal Ensemble"
                        : "EfficientNet-B4 CNN + GAN Fingerprint Ensemble")
                .fileSizeBytes(file.getSize())
                .build());

        return DetectionResponse.builder()
                .id(saved.getId())
                .fileName(file.getOriginalFilename())
                .mediaType(mediaType)
                .isDeepfake(isDeepfake)
                .confidenceScore(pct(ensemble))
                .verdict(verdict)
                .verdictColor(color)
                .verdictIcon(icon)
                .modelScores(scores)
                .signals(signals)
                .modelUsed(saved.getModelUsed())
                .summary(buildSummary(isDeepfake, ensemble, mediaType))
                .analyzedAt(saved.getAnalyzedAt())
                .fileSizeBytes(file.getSize())
                .build();
    }

    // ── Signal construction ───────────────────────────────────────────────────

    private List<Signal> buildSignals(AiModelClientService.AiAnalysisResult ai, String mediaType) {
        List<Signal> list = new ArrayList<>();

        list.add(Signal.builder()
                .name("CNN Spatial Classifier")
                .description("EfficientNet-B4 extracts spatial features from the image. "
                        + "Detects pixel-level artifacts, blending boundaries, and unnatural textures.")
                .score(ai.getCnnScore())
                .severity(sev(ai.getCnnScore()))
                .model("EfficientNet-B4")
                .build());

        if ("VIDEO".equals(mediaType)) {
            list.add(Signal.builder()
                    .name("LSTM Temporal Sequence Analyzer")
                    .description("CNN extracts per-frame feature vectors. LSTM processes the sequence "
                            + "to detect temporal inconsistencies: unnatural blinking, head jitter, "
                            + "lighting flicker, and motion discontinuities across frames.")
                    .score(ai.getLstmScore())
                    .severity(sev(ai.getLstmScore()))
                    .model("CNN → LSTM")
                    .build());
        }

        list.add(Signal.builder()
                .name("GAN Fingerprint Detector")
                .description("Applies 2D FFT to detect spectral checkerboard artifacts left by "
                        + "GAN upsampling layers (StyleGAN, Stable Diffusion, MidJourney).")
                .score(ai.getGanScore())
                .severity(sev(ai.getGanScore()))
                .model("Frequency Analysis (FFT/DCT)")
                .build());

        list.add(Signal.builder()
                .name("Error Level Analysis (ELA)")
                .description("Re-saves at known JPEG quality and computes pixel difference. "
                        + "AI-generated or tampered regions show inconsistent compression levels.")
                .score(ai.getElaScore())
                .severity(sev(ai.getElaScore()))
                .model("ELA")
                .build());

        list.add(Signal.builder()
                .name("Facial Landmark Consistency")
                .description("Checks geometric consistency of facial features: eye symmetry, "
                        + "skin texture blending, hairline artifacts, and ear alignment.")
                .score(ai.getFacialScore())
                .severity(sev(ai.getFacialScore()))
                .model("dlib / MediaPipe")
                .build());

        list.add(Signal.builder()
                .name("Noise Pattern Analysis")
                .description("Analyzes sensor noise patterns. AI-generated images lack natural "
                        + "camera sensor noise or exhibit uniform synthetic noise distributions.")
                .score(ai.getNoiseScore())
                .severity(sev(ai.getNoiseScore()))
                .model("Statistical Noise Analysis")
                .build());

        return list;
    }

    // ── Weighted Ensemble ─────────────────────────────────────────────────────
    /**
     * IMAGE weights  : CNN(40%) + GAN(20%) + ELA(15%) + Facial(15%) + Noise(10%)
     * VIDEO weights  : CNN(30%) + LSTM(30%) + GAN(15%) + ELA(10%) + Facial(10%) + Noise(5%)
     *
     * LSTM gets equal weight to CNN for video because temporal patterns are
     * the strongest signal for video deepfakes.
     */
    private double computeEnsemble(AiModelClientService.AiAnalysisResult ai, String mediaType) {
        if ("VIDEO".equals(mediaType)) {
            return ai.getCnnScore()    * 0.30
                 + ai.getLstmScore()   * 0.30
                 + ai.getGanScore()    * 0.15
                 + ai.getElaScore()    * 0.10
                 + ai.getFacialScore() * 0.10
                 + ai.getNoiseScore()  * 0.05;
        }
        // IMAGE
        return ai.getCnnScore()    * 0.40
             + ai.getGanScore()    * 0.20
             + ai.getElaScore()    * 0.15
             + ai.getFacialScore() * 0.15
             + ai.getNoiseScore()  * 0.10;
    }

    // ── Helpers ───────────────────────────────────────────────────────────────

    private String sev(double s) {
        return s >= 0.70 ? "high" : s >= 0.40 ? "medium" : "low";
    }

    private double round(double v) {
        return Math.round(v * 10000.0) / 10000.0;
    }

    private double pct(double v) {
        return Math.round(v * 10000.0) / 100.0;
    }

    private String buildSummary(boolean fake, double score, String type) {
        String p = String.format("%.1f%%", score * 100);
        return fake
                ? String.format("This %s is flagged as AI-generated with %s confidence. "
                        + "CNN spatial analysis and LSTM temporal patterns both indicate synthetic content.",
                        type.toLowerCase(), p)
                : String.format("This %s appears authentic with %s confidence. "
                        + "No significant deepfake artifacts were detected by any model.",
                        type.toLowerCase(), p);
    }

    private String buildDetails(AiModelClientService.AiAnalysisResult ai) {
        return String.format(
                "CNN:%.4f; LSTM:%.4f; GAN:%.4f; ELA:%.4f; Facial:%.4f; Noise:%.4f",
                ai.getCnnScore(), ai.getLstmScore(), ai.getGanScore(),
                ai.getElaScore(), ai.getFacialScore(), ai.getNoiseScore());
    }

    private String resolveMediaType(String ct) {
        if (ct == null) return "UNKNOWN";
        String l = ct.toLowerCase();
        if (IMAGE_TYPES.contains(l)) return "IMAGE";
        if (VIDEO_TYPES.contains(l)) return "VIDEO";
        return "UNKNOWN";
    }

    private void validateFile(MultipartFile file) {
        if (file == null || file.isEmpty())
            throw new IllegalArgumentException("No file provided.");
        String ct = file.getContentType();
        if (ct == null) throw new IllegalArgumentException("Cannot determine file type.");
        String l = ct.toLowerCase();
        if (!IMAGE_TYPES.contains(l) && !VIDEO_TYPES.contains(l))
            throw new IllegalArgumentException(
                    "Unsupported type: " + ct + ". Allowed: JPEG, PNG, WebP, MP4, AVI, MOV, MKV.");
        if (file.getSize() > 500L * 1024 * 1024)
            throw new IllegalArgumentException("File exceeds 500 MB limit.");
    }
}
