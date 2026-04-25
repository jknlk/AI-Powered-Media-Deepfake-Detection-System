import React, { useCallback, useState } from "react";
import { useDropzone } from "react-dropzone";
import { motion, AnimatePresence } from "framer-motion";
import { Upload, Film, Image, AlertCircle } from "lucide-react";

const ACCEPTED = {
  "image/jpeg": [".jpg", ".jpeg"],
  "image/png": [".png"],
  "image/webp": [".webp"],
  "video/mp4": [".mp4"],
  "video/avi": [".avi"],
  "video/mov": [".mov"],
  "video/mkv": [".mkv"],
  "video/webm": [".webm"],
};

export default function UploadZone({ onAnalyze, loading, uploadProgress }) {
  const [preview, setPreview] = useState(null);
  const [fileInfo, setFileInfo] = useState(null);
  const [error, setError] = useState("");

  const onDrop = useCallback(
    (accepted, rejected) => {
      setError("");
      if (rejected.length > 0) {
        setError("Unsupported file type. Upload JPEG, PNG, WebP, MP4, AVI, or MOV.");
        return;
      }
      const file = accepted[0];
      setFileInfo({ name: file.name, size: file.size, type: file.type });

      if (file.type.startsWith("image/")) {
        const url = URL.createObjectURL(file);
        setPreview({ url, type: "image" });
      } else {
        setPreview({ type: "video" });
      }

      onAnalyze(file);
    },
    [onAnalyze]
  );

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: ACCEPTED,
    maxFiles: 1,
    maxSize: 500 * 1024 * 1024,
    disabled: loading,
  });

  const formatSize = (bytes) => {
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  };

  return (
    <div className="upload-zone-wrapper">
      <div
        {...getRootProps()}
        className={`upload-zone ${isDragActive ? "drag-active" : ""} ${loading ? "disabled" : ""}`}
      >
        <input {...getInputProps()} />

        <AnimatePresence mode="wait">
          {loading ? (
            <motion.div
              key="loading"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              className="upload-loading"
            >
              <div className="spinner" />
              <p className="upload-loading-text">Analyzing media...</p>
              {uploadProgress < 100 && (
                <div className="progress-bar-wrap">
                  <div
                    className="progress-bar-fill"
                    style={{ width: `${uploadProgress}%` }}
                  />
                </div>
              )}
              <p className="upload-loading-sub">
                {uploadProgress < 100
                  ? `Uploading... ${uploadProgress}%`
                  : "Running CNN + LSTM analysis..."}
              </p>
            </motion.div>
          ) : preview ? (
            <motion.div
              key="preview"
              initial={{ opacity: 0, scale: 0.95 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0 }}
              className="upload-preview"
            >
              {preview.type === "image" ? (
                <img src={preview.url} alt="preview" className="preview-img" />
              ) : (
                <div className="preview-video-placeholder">
                  <Film size={48} color="#6366f1" />
                  <p>Video ready for analysis</p>
                </div>
              )}
              {fileInfo && (
                <div className="file-info">
                  <span className="file-name">{fileInfo.name}</span>
                  <span className="file-size">{formatSize(fileInfo.size)}</span>
                </div>
              )}
              <p className="drop-hint">Drop another file to re-analyze</p>
            </motion.div>
          ) : (
            <motion.div
              key="idle"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              className="upload-idle"
            >
              <Upload size={48} color="#6366f1" />
              <h3>Drop your media here</h3>
              <p>or click to browse</p>
              <div className="supported-types">
                <span><Image size={14} /> Images: JPEG, PNG, WebP</span>
                <span><Film size={14} /> Videos: MP4, AVI, MOV, MKV</span>
              </div>
              <p className="size-limit">Max 500 MB</p>
            </motion.div>
          )}
        </AnimatePresence>
      </div>

      {error && (
        <div className="upload-error">
          <AlertCircle size={16} />
          <span>{error}</span>
        </div>
      )}
    </div>
  );
}
