package com.deepfake.detector.controller;

import com.deepfake.detector.dto.*;
import com.deepfake.detector.service.*;
import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.http.*;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.multipart.MultipartFile;
import java.io.IOException;
import java.util.*;

@Slf4j
@RestController
@RequestMapping("/api/v1")
@RequiredArgsConstructor
public class DetectionController {

    private final DeepfakeAnalysisService analysisService;
    private final HistoryService historyService;

    /** POST /api/v1/detect — upload image or video for analysis */
    @PostMapping(value = "/detect", consumes = MediaType.MULTIPART_FORM_DATA_VALUE)
    public ResponseEntity<?> detect(@RequestParam("file") MultipartFile file) {
        try {
            DetectionResponse result = analysisService.analyze(file);
            return ResponseEntity.ok(result);
        } catch (IllegalArgumentException e) {
            return ResponseEntity.badRequest().body(Map.of("error", e.getMessage()));
        } catch (IOException e) {
            log.error("File processing error", e);
            return ResponseEntity.internalServerError()
                    .body(Map.of("error", "File processing failed: " + e.getMessage()));
        }
    }

    /** GET /api/v1/history */
    @GetMapping("/history")
    public ResponseEntity<List<DetectionResponse>> getHistory() {
        return ResponseEntity.ok(historyService.getHistory());
    }

    /** GET /api/v1/stats */
    @GetMapping("/stats")
    public ResponseEntity<StatsResponse> getStats() {
        return ResponseEntity.ok(historyService.getStats());
    }

    /** DELETE /api/v1/history/{id} */
    @DeleteMapping("/history/{id}")
    public ResponseEntity<Void> delete(@PathVariable Long id) {
        historyService.deleteResult(id);
        return ResponseEntity.noContent().build();
    }

    /** GET /api/v1/health */
    @GetMapping("/health")
    public ResponseEntity<Map<String, String>> health() {
        return ResponseEntity.ok(Map.of("status", "UP", "service", "Deepfake Detector API v1"));
    }
}
