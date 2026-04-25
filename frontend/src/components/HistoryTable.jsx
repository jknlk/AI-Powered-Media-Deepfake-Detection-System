import React from "react";
import { motion } from "framer-motion";
import { Trash2 } from "lucide-react";

export default function HistoryTable({ history, onDelete }) {
  if (!history || history.length === 0) {
    return <p className="no-history">No analysis history yet.</p>;
  }

  return (
    <div className="history-table-wrap">
      <table className="history-table">
        <thead>
          <tr>
            <th>File</th>
            <th>Type</th>
            <th>Verdict</th>
            <th>Confidence</th>
            <th>Analyzed</th>
            <th></th>
          </tr>
        </thead>
        <tbody>
          {history.map((r, i) => (
            <motion.tr
              key={r.id}
              initial={{ opacity: 0, x: -10 }}
              animate={{ opacity: 1, x: 0 }}
              transition={{ delay: i * 0.04 }}
              className={r.isDeepfake ? "row-fake" : "row-real"}
            >
              <td className="td-filename" title={r.fileName}>
                {r.fileName?.length > 28
                  ? r.fileName.substring(0, 25) + "..."
                  : r.fileName}
              </td>
              <td>
                <span className={`badge badge-${r.mediaType?.toLowerCase()}`}>
                  {r.mediaType}
                </span>
              </td>
              <td>
                <span className={`verdict-chip verdict-${r.verdictColor}`}>
                  {r.verdictIcon} {r.verdict}
                </span>
              </td>
              <td>
                <span
                  className="confidence-val"
                  style={{
                    color:
                      r.verdictColor === "red"
                        ? "#ef4444"
                        : r.verdictColor === "orange"
                        ? "#f59e0b"
                        : "#22c55e",
                  }}
                >
                  {r.confidenceScore}%
                </span>
              </td>
              <td className="td-date">
                {r.analyzedAt
                  ? new Date(r.analyzedAt).toLocaleString()
                  : "—"}
              </td>
              <td>
                <button
                  className="delete-btn"
                  onClick={() => onDelete(r.id)}
                  title="Delete"
                >
                  <Trash2 size={15} />
                </button>
              </td>
            </motion.tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
