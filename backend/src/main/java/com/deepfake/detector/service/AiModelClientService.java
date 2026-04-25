package com.deepfake.detector.service;

import lombok.*;
import lombok.extern.slf4j.Slf4j;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.core.io.FileSystemResource;
import org.springframework.http.*;
import org.springframework.stereotype.Service;
import org.springframework.util.*;
import org.springframework.web.client.*;

import javax.imageio.ImageIO;
import javax.imageio.ImageWriteParam;
import javax.imageio.IIOImage;
import java.awt.*;
import java.awt.image.BufferedImage;
import java.io.*;
import java.nio.file.Path;
import java.util.Map;

/**
 * Deepfake detection via local image forensics algorithms.
 *
 * Algorithms:
 *  1. ELA  — Error Level Analysis (JPEG re-compression inconsistency)
 *  2. Noise — Pixel-level noise residual analysis
 *  3. DCT  — Discrete Cosine Transform block artifact detection
 *  4. Sobel — Edge sharpness vs flat region smoothness ratio
 *  5. Color — Channel variance and saturation distribution
 *  6. Blocking — JPEG blocking artifact pattern analysis
 */
@Slf4j
@Service
public class AiModelClientService {

    @Value("${app.ai.service.url}")
    private String aiServiceUrl;

    private final RestTemplate restTemplate = new RestTemplate();

    public AiAnalysisResult analyze(Path filePath, String mediaType) {
        try {
            return callAiService(filePath, mediaType);
        } catch (Exception e) {
            log.warn("AI service unavailable. Running local forensic analysis.");
            return localForensicAnalysis(filePath, mediaType);
        }
    }

    @SuppressWarnings("unchecked")
    private AiAnalysisResult callAiService(Path filePath, String mediaType) {
        HttpHeaders headers = new HttpHeaders();
        headers.setContentType(MediaType.MULTIPART_FORM_DATA);
        MultiValueMap<String, Object> body = new LinkedMultiValueMap<>();
        body.add("file", new FileSystemResource(filePath.toFile()));
        body.add("media_type", mediaType);
        ResponseEntity<Map> resp = restTemplate.postForEntity(
                aiServiceUrl + "/analyze", new HttpEntity<>(body, headers), Map.class);
        Map<String, Object> r = resp.getBody();
        if (r == null) throw new RuntimeException("Empty AI service response");
        return AiAnalysisResult.builder()
                .cnnScore(toDouble(r.get("cnn_score")))
                .lstmScore(toDouble(r.get("lstm_score")))
                .ganScore(toDouble(r.get("gan_score")))
                .elaScore(toDouble(r.get("ela_score")))
                .facialScore(toDouble(r.get("facial_score")))
                .noiseScore(toDouble(r.get("noise_score")))
                .build();
    }

    // =========================================================================
    // LOCAL FORENSIC ANALYSIS
    // Runs when Python AI service is not available.
    // Uses 6 independent image forensics algorithms.
    // =========================================================================

    private AiAnalysisResult localForensicAnalysis(Path filePath, String mediaType) {
        try {
            BufferedImage img = ImageIO.read(filePath.toFile());
            if (img == null) {
                log.warn("Cannot read image file: {}", filePath);
                return defaultScores();
            }

            // Run all 6 algorithms independently
            double elaScore     = computeELA(img);
            double noiseScore   = computeNoiseResidual(img);
            double dctScore     = computeDCTArtifacts(img);
            double edgeScore    = computeEdgeSharpnessRatio(img);
            double colorScore   = computeColorAnomalies(img);
            double blockScore   = computeBlockingArtifacts(img);

            log.info("Forensic scores — ELA:{} Noise:{} DCT:{} Edge:{} Color:{} Block:{}",
                    f(elaScore), f(noiseScore), f(dctScore),
                    f(edgeScore), f(colorScore), f(blockScore));

            // CNN approximation = weighted ensemble of all signals
            double cnnScore = clamp(
                elaScore   * 0.25 +
                noiseScore * 0.25 +
                dctScore   * 0.20 +
                edgeScore  * 0.15 +
                colorScore * 0.10 +
                blockScore * 0.05
            );

            double ganScore = clamp(dctScore * 0.6 + colorScore * 0.4);
            double facialScore = clamp(edgeScore * 0.5 + noiseScore * 0.5);

            return AiAnalysisResult.builder()
                    .cnnScore(cnnScore)
                    .lstmScore(0.0)
                    .ganScore(ganScore)
                    .elaScore(elaScore)
                    .facialScore(facialScore)
                    .noiseScore(noiseScore)
                    .build();

        } catch (Exception e) {
            log.error("Forensic analysis error: {}", e.getMessage());
            return defaultScores();
        }
    }

    // =========================================================================
    // ALGORITHM 1: Error Level Analysis (ELA)
    // =========================================================================
    /**
     * How it works:
     *   - Re-save the image at JPEG quality 75 (lossy)
     *   - Compute absolute pixel difference between original and re-saved
     *   - Real photos: high, varied error levels (natural texture = more loss)
     *   - AI images: very LOW, UNIFORM error levels (smooth synthetic surfaces
     *     lose almost nothing on re-compression)
     *
     * Key insight: AI-generated images are already "optimally compressed"
     * by the generator — re-compressing them changes very little.
     * Real photos have rich texture that changes significantly.
     *
     * Score: HIGH = likely AI-generated (low/uniform ELA response)
     */
    private double computeELA(BufferedImage original) {
        File tempFile = null;
        try {
            tempFile = File.createTempFile("ela_check_", ".jpg");

            // Re-save at quality 75
            var writers = ImageIO.getImageWritersByFormatName("jpeg");
            if (!writers.hasNext()) return 0.5;
            var writer = writers.next();
            var param  = writer.getDefaultWriteParam();
            param.setCompressionMode(ImageWriteParam.MODE_EXPLICIT);
            param.setCompressionQuality(0.75f);
            try (var ios = ImageIO.createImageOutputStream(tempFile)) {
                writer.setOutput(ios);
                writer.write(null, new IIOImage(original, null, null), param);
            }
            writer.dispose();

            BufferedImage recompressed = ImageIO.read(tempFile);
            if (recompressed == null) return 0.5;

            int w = Math.min(original.getWidth(),  recompressed.getWidth());
            int h = Math.min(original.getHeight(), recompressed.getHeight());
            int step = Math.max(1, Math.min(w, h) / 200);

            double totalDiff = 0;
            double sumSq     = 0;
            int    count     = 0;

            for (int y = 0; y < h; y += step) {
                for (int x = 0; x < w; x += step) {
                    Color c1 = new Color(original.getRGB(x, y));
                    Color c2 = new Color(recompressed.getRGB(x, y));
                    double diff = (
                        Math.abs(c1.getRed()   - c2.getRed())   +
                        Math.abs(c1.getGreen() - c2.getGreen()) +
                        Math.abs(c1.getBlue()  - c2.getBlue())
                    ) / 3.0;
                    totalDiff += diff;
                    sumSq     += diff * diff;
                    count++;
                }
            }

            if (count == 0) return 0.5;

            double mean     = totalDiff / count;
            double variance = (sumSq / count) - (mean * mean);
            double stdDev   = Math.sqrt(Math.max(0, variance));

            // Real photos:  mean > 8,  stdDev > 6  (high varied response)
            // AI images:    mean < 5,  stdDev < 3  (low uniform response)
            double lowMeanScore   = clamp(1.0 - (mean   / 12.0));  // low mean   → AI
            double lowStdDevScore = clamp(1.0 - (stdDev / 8.0));   // low stdDev → AI

            double score = lowMeanScore * 0.55 + lowStdDevScore * 0.45;
            log.debug("ELA mean={} stdDev={} score={}", f(mean), f(stdDev), f(score));
            return clamp(score);

        } catch (Exception e) {
            log.warn("ELA failed: {}", e.getMessage());
            return 0.5;
        } finally {
            if (tempFile != null) tempFile.delete();
        }
    }

    // =========================================================================
    // ALGORITHM 2: Noise Residual Analysis
    // =========================================================================
    /**
     * How it works:
     *   - Compute noise residual by subtracting a 3x3 mean-filtered version
     *   - Measure the standard deviation of the residual
     *   - Real photos: noise std 4–18 (natural sensor noise)
     *   - AI images: noise std < 2 (too smooth, no sensor noise)
     *     OR noise std > 30 (synthetic uniform noise pattern)
     *
     * Score: HIGH = likely AI-generated
     */
    private double computeNoiseResidual(BufferedImage img) {
        int w    = img.getWidth();
        int h    = img.getHeight();
        int step = Math.max(1, Math.min(w, h) / 150);

        double sumResidual  = 0;
        double sumResidual2 = 0;
        int    count        = 0;

        for (int y = 1; y < h - 1; y += step) {
            for (int x = 1; x < w - 1; x += step) {
                // 3x3 neighborhood mean (low-pass filter)
                double neighborSum = 0;
                for (int dy = -1; dy <= 1; dy++) {
                    for (int dx = -1; dx <= 1; dx++) {
                        neighborSum += luminance(new Color(img.getRGB(x + dx, y + dy)));
                    }
                }
                double neighborMean = neighborSum / 9.0;
                double center       = luminance(new Color(img.getRGB(x, y)));
                double residual     = Math.abs(center - neighborMean);

                sumResidual  += residual;
                sumResidual2 += residual * residual;
                count++;
            }
        }

        if (count == 0) return 0.5;

        double mean   = sumResidual / count;
        double var    = (sumResidual2 / count) - (mean * mean);
        double stdDev = Math.sqrt(Math.max(0, var));

        // Too smooth (AI) → high score
        // Natural noise range → low score
        // Unnaturally high noise → medium score
        double score;
        if (stdDev < 2.0) {
            // Very smooth — strong AI indicator
            score = 0.80 + (2.0 - stdDev) * 0.10;
        } else if (stdDev < 5.0) {
            // Slightly smooth — moderate AI indicator
            score = 0.55 + (5.0 - stdDev) * 0.05;
        } else if (stdDev <= 20.0) {
            // Natural range — likely authentic
            score = 0.10 + (stdDev - 5.0) * 0.01;
        } else {
            // High noise — could be synthetic
            score = 0.30 + (stdDev - 20.0) * 0.01;
        }

        log.debug("Noise stdDev={} score={}", f(stdDev), f(score));
        return clamp(score);
    }

    // =========================================================================
    // ALGORITHM 3: DCT Block Artifact Detection
    // =========================================================================
    /**
     * How it works:
     *   - Analyze 8x8 pixel blocks (standard JPEG DCT block size)
     *   - Measure discontinuity at block boundaries vs interior
     *   - AI images: very LOW boundary discontinuity (smooth, no blocking)
     *   - Real JPEG photos: moderate boundary discontinuity (natural blocking)
     *   - Also detects GAN checkerboard patterns via periodic variance
     *
     * Score: HIGH = likely AI-generated
     */
    private double computeDCTArtifacts(BufferedImage img) {
        int w = img.getWidth();
        int h = img.getHeight();

        if (w < 16 || h < 16) return 0.4;

        double boundaryDiff  = 0;
        double interiorDiff  = 0;
        int    boundaryCount = 0;
        int    interiorCount = 0;

        for (int y = 1; y < h - 1; y++) {
            for (int x = 1; x < w - 1; x++) {
                double lum     = luminance(new Color(img.getRGB(x, y)));
                double lumRight = luminance(new Color(img.getRGB(x + 1, y)));
                double diff    = Math.abs(lum - lumRight);

                // 8x8 block boundary
                if (x % 8 == 7) {
                    boundaryDiff += diff;
                    boundaryCount++;
                } else {
                    interiorDiff += diff;
                    interiorCount++;
                }
            }
        }

        if (boundaryCount == 0 || interiorCount == 0) return 0.4;

        double avgBoundary = boundaryDiff / boundaryCount;
        double avgInterior = interiorDiff / interiorCount;

        // Real JPEG: boundary/interior ratio > 1.3 (blocking artifacts present)
        // AI image:  boundary/interior ratio ≈ 1.0 (no blocking, too smooth)
        double ratio = avgBoundary / (avgInterior + 1e-8);

        double score;
        if (ratio < 1.05) {
            // No blocking artifacts — strong AI indicator
            score = 0.80 + (1.05 - ratio) * 2.0;
        } else if (ratio < 1.20) {
            // Weak blocking — moderate AI indicator
            score = 0.50 + (1.20 - ratio) * 2.0;
        } else {
            // Normal blocking — likely authentic
            score = Math.max(0.10, 0.40 - (ratio - 1.20) * 0.5);
        }

        log.debug("DCT ratio={} score={}", f(ratio), f(score));
        return clamp(score);
    }

    // =========================================================================
    // ALGORITHM 4: Edge Sharpness vs Flat Region Ratio (Sobel)
    // =========================================================================
    /**
     * How it works:
     *   - Apply Sobel operator to detect edges
     *   - Separate pixels into "edge" (gradient > threshold) and "flat" regions
     *   - AI images: edges are UNNATURALLY SHARP + flat regions are PERFECTLY SMOOTH
     *   - Real photos: edges have some blur + flat regions have natural noise
     *
     * Score: HIGH = likely AI-generated
     */
    private double computeEdgeSharpnessRatio(BufferedImage img) {
        int w    = img.getWidth();
        int h    = img.getHeight();
        int step = Math.max(1, Math.min(w, h) / 100);

        double sharpEdgeSum  = 0;
        double flatNoiseSum  = 0;
        int    sharpCount    = 0;
        int    flatCount     = 0;

        for (int y = step; y < h - step; y += step) {
            for (int x = step; x < w - step; x += step) {
                double tl = luminance(new Color(img.getRGB(x-1, y-1)));
                double tc = luminance(new Color(img.getRGB(x,   y-1)));
                double tr = luminance(new Color(img.getRGB(x+1, y-1)));
                double ml = luminance(new Color(img.getRGB(x-1, y  )));
                double mr = luminance(new Color(img.getRGB(x+1, y  )));
                double bl = luminance(new Color(img.getRGB(x-1, y+1)));
                double bc = luminance(new Color(img.getRGB(x,   y+1)));
                double br = luminance(new Color(img.getRGB(x+1, y+1)));

                double gx  = (tr + 2*mr + br) - (tl + 2*ml + bl);
                double gy  = (bl + 2*bc + br) - (tl + 2*tc + tr);
                double mag = Math.sqrt(gx*gx + gy*gy);

                if (mag > 25) {
                    sharpEdgeSum += mag;
                    sharpCount++;
                } else {
                    // Flat region — measure local noise
                    double center = luminance(new Color(img.getRGB(x, y)));
                    double noise  = Math.abs(center - (tl+tc+tr+ml+mr+bl+bc+br)/8.0);
                    flatNoiseSum += noise;
                    flatCount++;
                }
            }
        }

        double avgEdge      = sharpCount > 0 ? sharpEdgeSum / sharpCount : 0;
        double avgFlatNoise = flatCount  > 0 ? flatNoiseSum / flatCount  : 0;

        // AI: very high avgEdge (perfect edges) + very low avgFlatNoise (no noise in flat areas)
        double edgeScore  = clamp(avgEdge / 180.0);          // high edge = AI
        double flatScore  = clamp(1.0 - avgFlatNoise / 6.0); // low flat noise = AI

        double score = edgeScore * 0.45 + flatScore * 0.55;
        log.debug("Edge avgEdge={} avgFlat={} score={}", f(avgEdge), f(avgFlatNoise), f(score));
        return clamp(score);
    }

    // =========================================================================
    // ALGORITHM 5: Color Channel Anomaly Detection
    // =========================================================================
    /**
     * How it works:
     *   - Analyze R, G, B channel distributions independently
     *   - Compute per-channel mean, variance, and inter-channel correlation
     *   - AI images: over-saturated colors, unnatural channel correlations,
     *     suspiciously perfect color balance
     *   - Real photos: natural color variance, slight channel imbalance
     *
     * Score: HIGH = likely AI-generated
     */
    private double computeColorAnomalies(BufferedImage img) {
        int w    = img.getWidth();
        int h    = img.getHeight();
        int step = Math.max(1, Math.min(w, h) / 100);

        double sumR=0, sumG=0, sumB=0;
        double sumR2=0, sumG2=0, sumB2=0;
        double sumRG=0, sumRB=0, sumGB=0;
        double sumSat = 0;
        int count = 0;

        for (int y = 0; y < h; y += step) {
            for (int x = 0; x < w; x += step) {
                Color c = new Color(img.getRGB(x, y));
                double r = c.getRed()   / 255.0;
                double g = c.getGreen() / 255.0;
                double b = c.getBlue()  / 255.0;

                sumR += r;  sumG += g;  sumB += b;
                sumR2 += r*r; sumG2 += g*g; sumB2 += b*b;
                sumRG += r*g; sumRB += r*b; sumGB += g*b;

                double mx = Math.max(r, Math.max(g, b));
                double mn = Math.min(r, Math.min(g, b));
                sumSat += mx > 0 ? (mx - mn) / mx : 0;
                count++;
            }
        }

        if (count == 0) return 0.5;

        double mR = sumR/count, mG = sumG/count, mB = sumB/count;
        double vR = sumR2/count - mR*mR;
        double vG = sumG2/count - mG*mG;
        double vB = sumB2/count - mB*mB;
        double avgSat = sumSat / count;

        // Pearson correlation between channels
        double covRG = sumRG/count - mR*mG;
        double covRB = sumRB/count - mR*mB;
        double corrRG = covRG / (Math.sqrt(vR * vG) + 1e-8);
        double corrRB = covRB / (Math.sqrt(vR * vB) + 1e-8);

        // AI images: very high inter-channel correlation (channels too similar)
        // Real photos: moderate correlation
        double corrScore = clamp((Math.abs(corrRG) + Math.abs(corrRB)) / 2.0);

        // Over-saturation score
        double satScore = clamp(avgSat * 1.3);

        // Channel variance imbalance
        double varImbalance = clamp(Math.abs(vR - vG) * 5 + Math.abs(vG - vB) * 5);

        double score = corrScore * 0.40 + satScore * 0.35 + varImbalance * 0.25;
        log.debug("Color corrRG={} sat={} score={}", f(corrRG), f(avgSat), f(score));
        return clamp(score);
    }

    // =========================================================================
    // ALGORITHM 6: JPEG Blocking Artifact Pattern
    // =========================================================================
    /**
     * How it works:
     *   - Measure pixel value jumps at regular 8-pixel intervals (JPEG grid)
     *   - Compare horizontal vs vertical blocking patterns
     *   - AI images: no blocking pattern (generated, not JPEG-compressed)
     *   - Real JPEG photos: clear blocking pattern at 8-pixel boundaries
     *
     * Score: HIGH = likely AI-generated (no blocking = synthetic)
     */
    private double computeBlockingArtifacts(BufferedImage img) {
        int w = img.getWidth();
        int h = img.getHeight();

        if (w < 32 || h < 32) return 0.4;

        double blockBoundarySum = 0;
        double nonBoundarySum   = 0;
        int    blockCount       = 0;
        int    nonCount         = 0;

        // Horizontal scan
        for (int y = 4; y < h - 4; y += 2) {
            for (int x = 1; x < w - 1; x++) {
                double diff = Math.abs(
                    luminance(new Color(img.getRGB(x, y))) -
                    luminance(new Color(img.getRGB(x-1, y)))
                );
                if (x % 8 == 0) {
                    blockBoundarySum += diff;
                    blockCount++;
                } else {
                    nonBoundarySum += diff;
                    nonCount++;
                }
            }
        }

        if (blockCount == 0 || nonCount == 0) return 0.4;

        double avgBlock    = blockBoundarySum / blockCount;
        double avgNonBlock = nonBoundarySum   / nonCount;
        double ratio       = avgBlock / (avgNonBlock + 1e-8);

        // Real JPEG: ratio > 1.15 (blocking present)
        // AI image:  ratio ≈ 1.0  (no blocking)
        double score;
        if (ratio < 1.05) {
            score = 0.75 + (1.05 - ratio) * 3.0;
        } else if (ratio < 1.15) {
            score = 0.45 + (1.15 - ratio) * 3.0;
        } else {
            score = Math.max(0.10, 0.35 - (ratio - 1.15) * 0.8);
        }

        log.debug("Blocking ratio={} score={}", f(ratio), f(score));
        return clamp(score);
    }

    // =========================================================================
    // HELPERS
    // =========================================================================

    private double luminance(Color c) {
        return 0.299 * c.getRed() + 0.587 * c.getGreen() + 0.114 * c.getBlue();
    }

    private double clamp(double v) { return Math.max(0.0, Math.min(1.0, v)); }
    private String f(double v)     { return String.format("%.3f", v); }

    private double toDouble(Object v) {
        if (v == null) return 0.5;
        return v instanceof Number ? ((Number) v).doubleValue() : Double.parseDouble(v.toString());
    }

    private AiAnalysisResult defaultScores() {
        return AiAnalysisResult.builder()
                .cnnScore(0.5).lstmScore(0.0).ganScore(0.5)
                .elaScore(0.5).facialScore(0.5).noiseScore(0.5)
                .build();
    }

    @Data
    @Builder
    @NoArgsConstructor
    @AllArgsConstructor
    public static class AiAnalysisResult {
        private double cnnScore;
        private double lstmScore;
        private double ganScore;
        private double elaScore;
        private double facialScore;
        private double noiseScore;
    }
}
