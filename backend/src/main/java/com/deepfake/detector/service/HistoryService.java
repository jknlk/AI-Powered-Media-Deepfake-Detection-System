package com.deepfake.detector.service;

import com.deepfake.detector.dto.*;
import com.deepfake.detector.dto.DetectionResponse.*;
import com.deepfake.detector.model.DetectionResult;
import com.deepfake.detector.repository.DetectionResultRepository;
import lombok.RequiredArgsConstructor;
import org.springframework.stereotype.Service;
import java.util.List;
import java.util.stream.Collectors;

@Service
@RequiredArgsConstructor
public class HistoryService {

    private final DetectionResultRepository repository;

    public List<DetectionResponse> getHistory() {
        return repository.findAllByOrderByAnalyzedAtDesc()
                .stream().map(this::toResponse).collect(Collectors.toList());
    }

    public StatsResponse getStats() {
        long total  = repository.count();
        long fakes  = repository.countDeepfakes();
        long real   = repository.countAuthentic();
        Double avgC = repository.avgDeepfakeConfidence();
        double pct  = total > 0 ? Math.round(fakes * 1000.0 / total) / 10.0 : 0.0;
        return StatsResponse.builder()
                .totalAnalyzed(total)
                .deepfakesDetected(fakes)
                .authenticMedia(real)
                .deepfakePercentage(pct)
                .avgDeepfakeConfidence(avgC != null ? Math.round(avgC * 1000.0) / 10.0 : 0.0)
                .build();
    }

    public void deleteResult(Long id) {
        repository.deleteById(id);
    }

    private DetectionResponse toResponse(DetectionResult r) {
        double score = r.getConfidenceScore();
        return DetectionResponse.builder()
                .id(r.getId())
                .fileName(r.getOriginalFileName())
                .mediaType(r.getMediaType())
                .isDeepfake(r.isDeepfake())
                .confidenceScore(Math.round(score * 10000.0) / 100.0)
                .verdict(r.getVerdict())
                .verdictColor(r.isDeepfake() ? (score >= 0.75 ? "red" : "orange") : "green")
                .verdictIcon(r.isDeepfake() ? "🤖" : "✅")
                .modelScores(ModelScores.builder()
                        .cnnScore(r.getCnnScore())
                        .lstmScore(r.getLstmScore())
                        .ganScore(r.getGanScore())
                        .elaScore(r.getElaScore())
                        .facialScore(r.getFacialScore())
                        .noiseScore(r.getNoiseScore())
                        .ensembleScore(score)
                        .build())
                .modelUsed(r.getModelUsed())
                .analyzedAt(r.getAnalyzedAt())
                .fileSizeBytes(r.getFileSizeBytes())
                .build();
    }
}
