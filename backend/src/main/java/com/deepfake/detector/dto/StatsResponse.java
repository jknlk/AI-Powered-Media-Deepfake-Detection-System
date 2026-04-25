package com.deepfake.detector.dto;

import lombok.*;

@Data
@Builder
@NoArgsConstructor
@AllArgsConstructor
public class StatsResponse {
    private long totalAnalyzed;
    private long deepfakesDetected;
    private long authenticMedia;
    private double deepfakePercentage;
    private double avgDeepfakeConfidence;
}
