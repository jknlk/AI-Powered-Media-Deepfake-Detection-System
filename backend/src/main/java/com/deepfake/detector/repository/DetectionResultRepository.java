package com.deepfake.detector.repository;

import com.deepfake.detector.model.DetectionResult;
import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.data.jpa.repository.Query;
import org.springframework.stereotype.Repository;
import java.util.List;

@Repository
public interface DetectionResultRepository extends JpaRepository<DetectionResult, Long> {

    List<DetectionResult> findAllByOrderByAnalyzedAtDesc();

    @Query("SELECT COUNT(d) FROM DetectionResult d WHERE d.isDeepfake = true")
    long countDeepfakes();

    @Query("SELECT COUNT(d) FROM DetectionResult d WHERE d.isDeepfake = false")
    long countAuthentic();

    @Query("SELECT AVG(d.confidenceScore) FROM DetectionResult d WHERE d.isDeepfake = true")
    Double avgDeepfakeConfidence();
}
