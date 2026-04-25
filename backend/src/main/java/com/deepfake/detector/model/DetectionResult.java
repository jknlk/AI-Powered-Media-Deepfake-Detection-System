package com.deepfake.detector.model;

import jakarta.persistence.*;
import lombok.*;
import java.time.LocalDateTime;

@Entity
@Table(name = "detection_results")
@Data
@Builder
@NoArgsConstructor
@AllArgsConstructor
public class DetectionResult {

    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    private Long id;

    @Column(nullable = false)
    private String originalFileName;

    @Column(nullable = false)
    private String storedFileName;

    @Column(nullable = false)
    private String storedFilePath;

    /** IMAGE or VIDEO */
    @Column(nullable = false)
    private String mediaType;

    /** true = deepfake / AI-generated */
    @Column(nullable = false)
    private boolean isDeepfake;

    /** 0.0 – 1.0  (1.0 = 100% deepfake) */
    @Column(nullable = false)
    private double confidenceScore;

    @Column(nullable = false)
    private String verdict;

    /** CNN score from EfficientNet-B4 */
    private double cnnScore;

    /** LSTM temporal score (video only) */
    private double lstmScore;

    /** GAN frequency fingerprint score */
    private double ganScore;

    /** Error Level Analysis score */
    private double elaScore;

    /** Facial landmark consistency score */
    private double facialScore;

    /** Noise pattern score */
    private double noiseScore;

    @Column(length = 2000)
    private String analysisDetails;

    private String modelUsed;

    private long fileSizeBytes;

    @Column(nullable = false)
    private LocalDateTime analyzedAt;

    @PrePersist
    protected void onCreate() {
        analyzedAt = LocalDateTime.now();
    }
}
