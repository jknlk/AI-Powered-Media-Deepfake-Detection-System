import React from "react";
import { motion } from "framer-motion";
import { ShieldAlert, ShieldCheck, BarChart2, Percent } from "lucide-react";

export default function StatsPanel({ stats }) {
  if (!stats) return null;

  const cards = [
    {
      label: "Total Analyzed",
      value: stats.totalAnalyzed,
      icon: <BarChart2 size={22} />,
      color: "#6366f1",
      bg: "#eef2ff",
    },
    {
      label: "Deepfakes Detected",
      value: stats.deepfakesDetected,
      icon: <ShieldAlert size={22} />,
      color: "#ef4444",
      bg: "#fef2f2",
    },
    {
      label: "Authentic Media",
      value: stats.authenticMedia,
      icon: <ShieldCheck size={22} />,
      color: "#22c55e",
      bg: "#f0fdf4",
    },
    {
      label: "Deepfake Rate",
      value: `${stats.deepfakePercentage}%`,
      icon: <Percent size={22} />,
      color: "#f59e0b",
      bg: "#fffbeb",
    },
  ];

  return (
    <div className="stats-panel">
      {cards.map((c, i) => (
        <motion.div
          key={c.label}
          className="stat-card"
          style={{ background: c.bg, borderColor: c.color }}
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: i * 0.1 }}
        >
          <div className="stat-icon" style={{ color: c.color }}>{c.icon}</div>
          <div className="stat-value" style={{ color: c.color }}>{c.value}</div>
          <div className="stat-label">{c.label}</div>
        </motion.div>
      ))}
    </div>
  );
}
