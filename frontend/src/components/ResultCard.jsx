import React, { useState } from "react";
import { motion } from "framer-motion";
import { CircularProgressbar, buildStyles } from "react-circular-progressbar";
import "react-circular-progressbar/dist/styles.css";
import SignalBar from "./SignalBar";
import { ChevronDown, ChevronUp, Brain, Cpu } from "lucide-react";

const COLOR_MAP = {
  red:    { hex: "#ef4444", light: "#fef2f2", label: "HIGH RISK" },
  orange: { hex: "#f59e0b", light: "#fffbeb", label: "MEDIUM RISK" },
  green:  { hex: "#22c55e", light: "#f0fdf4", label: "AUTHENTIC" },
};

export default function ResultCard({ result }) {
  const [showSignals, setShowSignals] = useState(true);
  const [showScores,  setShowScores]  = useState(false);

  const colors = COLOR_MAP[result.verdictColor] || COLOR_MAP.green;
  const pct    = result.confidenceScore;

  const modelScores = result.modelScores || {};

  return (
    <motion.div
      className="result-card"
      style={{ borderColor: colors.hex, background: colors.light }}
      initial={{ opacity: 0, y: 30 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5 }}
    >
      {/* ── Header ── */}
      <div className="result-header">
        <div className="result-icon-wrap">
          <span className="result-icon">{result.verdictIcon}</span>
        </div>

        <div className="result-title-wrap">
          <h2 className="result-verdict" style={{ color: colors.hex }}>
            {result.verdict}
          </h2>
          <p className="result-filename">{result.fileName}</p>
          <span
            className="result-risk-badge"
            style={{ background: colors.hex }}
          >
            {colors.label}
          </span>
        </div>

        <div className="result-gauge">
          <CircularProgressbar
            value={pct}
            text={`${pct}%`}
            styles={buildStyles({
              pathColor: colors.hex,
              textColor: colors.hex,
              trailColor: "#e5e7eb",
              textSize: "18px",
            })}
          />
          <p className="gauge-label">Confidence</p>
        </div>
      </div>

      {/* ── Summary ── */}
      {result.summary && (
        <p className="result-summary">{result.summary}</p>
      )}

      {/* ── Model Used ── */}
      <div className="result-model-tag">
        <Brain size={14} />
        <span>{result.modelUsed}</span>
      </div>

      {/* ── Per-Model Scores ── */}
      <button
        className="section-toggle"
        onClick={() => setShowScores(!showScores)}
      >
        <Cpu size={16} />
        <span>Model Score Breakdown</span>
        {showScores ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
      </button>

      {showScores && (
        <motion.div
          className="model-scores-grid"
          initial={{ opacity: 0, height: 0 }}
          animate={{ opacity: 1, height: "auto" }}
        >
          {[
            { label: "CNN (EfficientNet-B4)", key: "cnnScore",    desc: "Spatial artifact detection" },
            { label: "LSTM Temporal",         key: "lstmScore",   desc: "Frame sequence analysis (video)" },
            { label: "GAN Fingerprint",       key: "ganScore",    desc: "FFT spectral artifacts" },
            { label: "ELA",                   key: "elaScore",    desc: "Compression inconsistency" },
            { label: "Facial Landmark",       key: "facialScore", desc: "Geometry anomalies" },
            { label: "Noise Pattern",         key: "noiseScore",  desc: "Sensor noise analysis" },
          ].map(({ label, key, desc }) => {
            const val = modelScores[key];
            if (val === undefined || val === 0) return null;
            const p = Math.round(val * 100);
            const c = p >= 70 ? "#ef4444" : p >= 40 ? "#f59e0b" : "#22c55e";
            return (
              <div key={key} className="model-score-item">
                <div className="model-score-header">
                  <span className="model-score-label">{label}</span>
                  <span className="model-score-val" style={{ color: c }}>{p}%</span>
                </div>
                <p className="model-score-desc">{desc}</p>
                <div className="model-score-track">
                  <motion.div
                    className="model-score-fill"
                    style={{ background: c }}
                    initial={{ width: 0 }}
                    animate={{ width: `${p}%` }}
                    transition={{ duration: 0.7, ease: "easeOut" }}
                  />
                </div>
              </div>
            );
          })}
        </motion.div>
      )}

      {/* ── Signal Details ── */}
      {result.signals && result.signals.length > 0 && (
        <>
          <button
            className="section-toggle"
            onClick={() => setShowSignals(!showSignals)}
          >
            <Brain size={16} />
            <span>Detection Signal Details</span>
            {showSignals ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
          </button>

          {showSignals && (
            <motion.div
              className="signals-list"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
            >
              {result.signals.map((s, i) => (
                <SignalBar key={i} signal={s} />
              ))}
            </motion.div>
          )}
        </>
      )}

      {/* ── Meta ── */}
      <div className="result-meta">
        <span>📁 {result.mediaType}</span>
        <span>📦 {result.fileSizeBytes
          ? `${(result.fileSizeBytes / (1024 * 1024)).toFixed(2)} MB`
          : "—"}</span>
        <span>🕐 {result.analyzedAt
          ? new Date(result.analyzedAt).toLocaleString()
          : "—"}</span>
      </div>
    </motion.div>
  );
}
