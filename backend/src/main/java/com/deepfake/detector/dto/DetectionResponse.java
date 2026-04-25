package com.deepfake.detector.dto;

import lombok.*;
import java.time.LocalDateTime;
import java.util.List;

@Data
@Builder
@NoArgsConstructor
@AllArgsConstructor
public class DetectionResponse {

    private Long id;
    private String fileName;
    private String mediaType;
    private boolean isDeepfake;

    /** Percentage 0–100 */
    private double confidenceScore;

    private String verdict;
    private String verdictColor;   // "red" | "orange" | "green"
    private String verdictIcon;    // emoji

    /** Per-model signal breakdown */
    private ModelScores modelScores;

    /** Human-readable signal list */
    private List<Signal> signals;

    private String modelUsed;
    private String summary;
    private LocalDateTime analyzedAt;
    private long fileSizeBytes;

    // ── Nested DTOs ──────────────────────────────────────────────────────────

    @Data
    @Builder
    @NoArgsConstructor
    @AllArgsConstructor
    public static class ModelScores {
        private double cnnScore;       // EfficientNet-B4
        private double lstmScore;      // LSTM temporal (video)
        private double ganScore;       // GAN fingerprint
        private double elaScore;       // Error Level Analysis
        private double facialScore;    // Facial landmark
        private double noiseScore;     // Noise pattern
        private double ensembleScore;  // Final weighted score
    }

    @Data
    @Builder
    @NoArgsConstructor
    @AllArgsConstructor
    public static class Signal {
        private String name;
        private String description;
        private double score;          // 0.0 – 1.0
        private String severity;       // "high" | "medium" | "low"
        private String model;          // which model produced this
    }
}
