import React, { useEffect, useState } from "react";
import { fetchInspections } from "../api/client.js";
import { normalizeInspectionRecord } from "../utils/analytics.js";
import { QualityBadge, ReviewStatusBadge } from "../components/StatusBadges.jsx";

export function HistoryPage({ batches, refreshSignal }) {
  const [selectedBatchFilter, setSelectedBatchFilter] = useState("");
  const [reviewFilter, setReviewFilter] = useState("ALL");
  const [records, setRecords] = useState([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    async function load() {
      setLoading(true);
      setError("");
      try {
        const res = await fetchInspections({ batchId: selectedBatchFilter });
        if (!active) return;
        const batchLookup = {};
        for (const b of batches) {
          batchLookup[b.id] = b;
        }
        const normalized = (res.items || []).map((item) =>
          normalizeInspectionRecord(item, batchLookup)
        );
        setRecords(normalized);
        setTotal(res.total || 0);
      } catch (err) {
        if (!active) return;
        setError(err.message || "Failed to load inspection history.");
      } finally {
        if (active) setLoading(false);
      }
    }
    load();
    return () => {
      active = false;
    };
  }, [selectedBatchFilter, batches, refreshSignal]);

  const filteredRecords = records.filter((item) => {
    if (reviewFilter === "NEEDS_REVIEW") return item.needsHumanReview;
    if (reviewFilter === "APPROVED_AUTO") return !item.needsHumanReview;
    return true;
  });

  return (
    <section className="card">
      <div className="card-header">
        <h2 className="card-title">Inspection History ({filteredRecords.length} of {total})</h2>
        <div style={{ display: "flex", gap: "0.65rem", flexWrap: "wrap" }}>
          <select
            aria-label="Filter by batch"
            value={selectedBatchFilter}
            onChange={(e) => setSelectedBatchFilter(e.target.value)}
            style={{
              padding: "0.48rem 0.7rem",
              borderRadius: "8px",
              border: "1px solid var(--border-color)",
            }}
          >
            <option value="">All Registered Batches</option>
            {batches.map((b) => (
              <option key={b.id} value={b.id}>
                {b.batch_code} — {b.produce_type}
              </option>
            ))}
          </select>

          <select
            aria-label="Filter by review status"
            value={reviewFilter}
            onChange={(e) => setReviewFilter(e.target.value)}
            style={{
              padding: "0.48rem 0.7rem",
              borderRadius: "8px",
              border: "1px solid var(--border-color)",
            }}
          >
            <option value="ALL">All Statuses</option>
            <option value="APPROVED_AUTO">AI Auto-Approved Only</option>
            <option value="NEEDS_REVIEW">Needs Human Review Only</option>
          </select>
        </div>
      </div>

      {error && (
        <div className="banner banner-error" role="alert">
          {error}
        </div>
      )}

      {loading ? (
        <div className="empty-state">Loading inspection records from backend...</div>
      ) : filteredRecords.length === 0 ? (
        <div className="empty-state">
          No saved inspection records match the current filter. Link an image inspection to a batch
          to record inspection history.
        </div>
      ) : (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Timestamp</th>
                <th>Batch</th>
                <th>Fruit</th>
                <th>Visible Quality</th>
                <th>Confidence</th>
                <th>Prediction / Review Status</th>
                <th>Warnings & Reasons</th>
              </tr>
            </thead>
            <tbody>
              {filteredRecords.map((item) => (
                <tr key={item.id}>
                  <td>{new Date(item.inspectedAt).toLocaleString()}</td>
                  <td>
                    <strong>{item.batchCode}</strong>
                    <div style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>
                      {item.inspectorType}
                    </div>
                  </td>
                  <td>{item.predictedFruit}</td>
                  <td>
                    <QualityBadge qualityClass={item.qualityClass} />
                  </td>
                  <td>
                    {item.confidence !== null ? `${(item.confidence * 100).toFixed(1)}%` : "—"}
                  </td>
                  <td>
                    <ReviewStatusBadge
                      needsHumanReview={item.needsHumanReview}
                      inspectorType={item.inspectorType}
                    />
                  </td>
                  <td style={{ maxWidth: "280px", fontSize: "0.82rem" }}>
                    {[...item.reviewReasons, ...item.qualityWarnings].length > 0 ? (
                      <ul style={{ margin: 0, paddingLeft: "1.1rem" }}>
                        {[...item.reviewReasons, ...item.qualityWarnings].map((msg, idx) => (
                          <li key={idx}>{msg}</li>
                        ))}
                      </ul>
                    ) : (
                      <span style={{ color: "var(--text-muted)" }}>None</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
