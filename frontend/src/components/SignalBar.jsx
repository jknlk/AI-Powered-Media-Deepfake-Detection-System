import React from "react";
import { motion } from "framer-motion";

const SEV_COLORS = {
  high:   { bar: "#ef4444", bg: "#fef2f2", text: "#b91c1c" },
  medium: { bar: "#f59e0b", bg: "#fffbeb", text: "#b45309" },
  low:    { bar: "#22c55e", bg: "#f0fdf4", text: "#15803d" },
};

export default function SignalBar({ signal }) {
  const pct     = Math.round(signal.score * 100);
  const colors  = SEV_COLORS[signal.severity] || SEV_COLORS.low;

  return (
    <div className="signal-bar" style={{ background: colors.bg }}>
      <div className="signal-header">
        <div className="signal-name-wrap">
          <span className="signal-name">{signal.name}</span>
          {signal.model && (
            <span className="signal-model-tag">{signal.model}</span>
          )}
        </div>
        <span className="signal-pct" style={{ color: colors.text }}>
          {pct}%
        </span>
      </div>

      {signal.description && (
        <p className="signal-desc">{signal.description}</p>
      )}

      <div className="signal-track">
        <motion.div
          className="signal-fill"
          style={{ background: colors.bar }}
          initial={{ width: 0 }}
          animate={{ width: `${pct}%` }}
          transition={{ duration: 0.8, ease: "easeOut" }}
        />
      </div>

      <span
        className="signal-severity-badge"
        style={{ background: colors.bar, color: "#fff" }}
      >
        {signal.severity.toUpperCase()} RISK
      </span>
    </div>
  );
}
