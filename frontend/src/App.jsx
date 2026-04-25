import React, { useState, useEffect, useCallback } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { Shield, History, BarChart2, Info } from "lucide-react";
import UploadZone from "./components/UploadZone";
import ResultCard from "./components/ResultCard";
import StatsPanel from "./components/StatsPanel";
import HistoryTable from "./components/HistoryTable";
import { detectMedia, getHistory, getStats, deleteResult } from "./api/detectionApi";
import "./index.css";

const TABS = ["Detect", "History", "Stats", "About"];

export default function App() {
  const [activeTab,      setActiveTab]      = useState("Detect");
  const [loading,        setLoading]        = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [result,         setResult]         = useState(null);
  const [error,          setError]          = useState("");
  const [history,        setHistory]        = useState([]);
  const [stats,          setStats]          = useState(null);

  // Load history + stats on mount
  useEffect(() => {
    fetchHistory();
    fetchStats();
  }, []);

  const fetchHistory = async () => {
    try { setHistory(await getHistory()); } catch (_) {}
  };

  const fetchStats = async () => {
    try { setStats(await getStats()); } catch (_) {}
  };

  const handleAnalyze = useCallback(async (file) => {
    setLoading(true);
    setResult(null);
    setError("");
    setUploadProgress(0);

    try {
      const data = await detectMedia(file, setUploadProgress);
      setResult(data);
      await fetchHistory();
      await fetchStats();
    } catch (err) {
      const msg = err.response?.data?.error || "Analysis failed. Is the backend running?";
      setError(msg);
    } finally {
      setLoading(false);
    }
  }, []);

  const handleDelete = async (id) => {
    try {
      await deleteResult(id);
      await fetchHistory();
      await fetchStats();
    } catch (_) {}
  };

  return (
    <div className="app">
      {/* ── Header ── */}
      <header className="app-header">
        <div className="header-inner">
          <div className="logo">
            <Shield size={28} color="#6366f1" />
            <div>
              <h1>DeepFake Detector</h1>
              <p>CNN + LSTM Deep Learning Analysis</p>
            </div>
          </div>
          <nav className="tab-nav">
            {TABS.map((tab) => (
              <button
                key={tab}
                className={`tab-btn ${activeTab === tab ? "active" : ""}`}
                onClick={() => setActiveTab(tab)}
              >
                {tab === "Detect"  && <Shield  size={15} />}
                {tab === "History" && <History size={15} />}
                {tab === "Stats"   && <BarChart2 size={15} />}
                {tab === "About"   && <Info    size={15} />}
                {tab}
              </button>
            ))}
          </nav>
        </div>
      </header>

      {/* ── Main ── */}
      <main className="app-main">
        <AnimatePresence mode="wait">

          {/* ── Detect Tab ── */}
          {activeTab === "Detect" && (
            <motion.div
              key="detect"
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0 }}
              className="detect-layout"
            >
              <div className="detect-left">
                <div className="section-header">
                  <h2>Upload Media</h2>
                  <p>Upload an image or video to detect if it's AI-generated or authentic</p>
                </div>
                <UploadZone
                  onAnalyze={handleAnalyze}
                  loading={loading}
                  uploadProgress={uploadProgress}
                />
                {error && (
                  <div className="error-banner">⚠️ {error}</div>
                )}
              </div>

              <div className="detect-right">
                {result ? (
                  <ResultCard result={result} />
                ) : (
                  <div className="result-placeholder">
                    <Shield size={64} color="#d1d5db" />
                    <h3>No result yet</h3>
                    <p>Upload a file to see the analysis</p>
                    <div className="algo-info">
                      <h4>Detection Models</h4>
                      <ul>
                        <li>🧠 <strong>EfficientNet-B4 CNN</strong> — spatial artifact detection</li>
                        <li>🔄 <strong>CNN + Bidirectional LSTM</strong> — temporal sequence analysis</li>
                        <li>📡 <strong>GAN Fingerprint (FFT)</strong> — frequency domain artifacts</li>
                        <li>🔍 <strong>Error Level Analysis</strong> — compression inconsistency</li>
                        <li>👤 <strong>Facial Landmark</strong> — geometry anomalies</li>
                        <li>📊 <strong>Noise Pattern</strong> — sensor noise analysis</li>
                      </ul>
                    </div>
                  </div>
                )}
              </div>
            </motion.div>
          )}

          {/* ── History Tab ── */}
          {activeTab === "History" && (
            <motion.div
              key="history"
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0 }}
              className="tab-content"
            >
              <div className="section-header">
                <h2>Analysis History</h2>
                <p>{history.length} records</p>
              </div>
              <HistoryTable history={history} onDelete={handleDelete} />
            </motion.div>
          )}

          {/* ── Stats Tab ── */}
          {activeTab === "Stats" && (
            <motion.div
              key="stats"
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0 }}
              className="tab-content"
            >
              <div className="section-header">
                <h2>Detection Statistics</h2>
                <p>Aggregate results across all analyzed media</p>
              </div>
              <StatsPanel stats={stats} />
            </motion.div>
          )}

          {/* ── About Tab ── */}
          {activeTab === "About" && (
            <motion.div
              key="about"
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0 }}
              className="tab-content about-tab"
            >
              <h2>How It Works</h2>

              <div className="about-section">
                <h3>🧠 CNN — EfficientNet-B4 (Spatial Analysis)</h3>
                <p>
                  EfficientNet-B4 is a convolutional neural network pre-trained on ImageNet
                  and fine-tuned on the FaceForensics++ and DFDC datasets. It analyzes
                  individual frames for pixel-level artifacts: blending boundaries, unnatural
                  textures, and compression inconsistencies invisible to the human eye.
                </p>
              </div>

              <div className="about-section">
                <h3>🔄 CNN + Bidirectional LSTM (Temporal Analysis)</h3>
                <p>
                  For videos, the CNN extracts a 1792-dimensional feature vector from each
                  sampled frame. The Bidirectional LSTM then processes this sequence of
                  feature vectors to detect temporal inconsistencies: unnatural blinking,
                  head movement jitter, lighting flicker, and mouth movement artifacts.
                  The bidirectional design captures both forward and backward temporal context.
                </p>
              </div>

              <div className="about-section">
                <h3>📡 GAN Fingerprint Detection (FFT)</h3>
                <p>
                  Every GAN (StyleGAN, Stable Diffusion, MidJourney) leaves spectral
                  checkerboard artifacts in the frequency domain caused by transposed
                  convolution upsampling. A 2D FFT is applied and energy at artifact
                  frequencies is measured.
                </p>
              </div>

              <div className="about-section">
                <h3>🔍 Error Level Analysis (ELA)</h3>
                <p>
                  The image is re-saved at a known JPEG quality level. The pixel difference
                  between original and re-saved reveals inconsistent compression regions —
                  a strong indicator of AI generation or digital manipulation.
                </p>
              </div>

              <div className="about-section">
                <h3>⚖️ Weighted Ensemble</h3>
                <p>
                  <strong>Image:</strong> CNN(40%) + GAN(20%) + ELA(15%) + Facial(15%) + Noise(10%)<br/>
                  <strong>Video:</strong> CNN(30%) + LSTM(30%) + GAN(15%) + ELA(10%) + Facial(10%) + Noise(5%)
                </p>
                <p>
                  LSTM gets equal weight to CNN for video because temporal patterns are
                  the strongest signal for video deepfakes.
                </p>
              </div>

              <div className="about-section">
                <h3>📚 Training Datasets</h3>
                <ul>
                  <li><strong>FaceForensics++</strong> — 1000 videos, face swap & expression transfer</li>
                  <li><strong>DFDC (Facebook)</strong> — 100k+ videos, large-scale deepfake challenge</li>
                  <li><strong>Celeb-DF v2</strong> — 590 high-quality celebrity deepfake videos</li>
                  <li><strong>CIFAKE</strong> — 60k AI-generated vs real images</li>
                </ul>
              </div>
            </motion.div>
          )}

        </AnimatePresence>
      </main>
    </div>
  );
}
