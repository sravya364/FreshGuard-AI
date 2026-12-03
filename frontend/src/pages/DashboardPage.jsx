import React from "react";
import {
  QualityBadge,
  ReviewStatusBadge,
  ScopeLimitationBanner,
} from "../components/StatusBadges.jsx";

export function DashboardPage({ summary, loading, error, onNavigate }) {
  return (
    <div>
      <ScopeLimitationBanner />

      {error && (
        <div className="banner banner-error" role="alert">
          <strong>Backend Error:</strong> {error}
        </div>
      )}

      <section className="kpi-grid" aria-label="Inspection KPIs">
        <div className="card">
          <div className="kpi-label">Total Batch Inspections</div>
          <div className="kpi-value">{loading ? "—" : summary.totalInspections}</div>
          <div className="kpi-meta">
            Across {loading ? "—" : summary.totalBatches} registered produce batches
          </div>
        </div>

        <div className="card">
          <div className="kpi-label">Fresh Predictions</div>
          <div className="kpi-value" style={{ color: "var(--fresh-text)" }}>
            {loading ? "—" : summary.freshCount}
          </div>
          <div className="kpi-meta">Visible surface classified as Fresh</div>
        </div>

        <div className="card">
          <div className="kpi-label">Spoiled Predictions</div>
          <div className="kpi-value" style={{ color: "var(--spoiled-text)" }}>
            {loading ? "—" : summary.spoiledCount}
          </div>
          <div className="kpi-meta">Visible surface classified as Spoiled</div>
        </div>

        <div className="card">
          <div className="kpi-label">Needs Human Review</div>
          <div className="kpi-value" style={{ color: "var(--review-text)" }}>
            {loading ? "—" : summary.humanReviewCount}
          </div>
          <div className="kpi-meta">
            {summary.humanReviewRate}% flagged ({summary.aiApprovedCount} AI auto-approved)
          </div>
        </div>
      </section>

      <section className="card">
        <div className="card-header">
          <h2 className="card-title">Recent Inspection Activity</h2>
          <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
            <button
              type="button"
              className="btn btn-primary btn-sm"
              onClick={() => onNavigate("inspect")}
            >
              New Fruit Inspection
            </button>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => onNavigate("history")}
            >
              View All History
            </button>
          </div>
        </div>

        {loading ? (
          <div className="empty-state">Loading recent inspection activity...</div>
        ) : summary.recentActivity.length === 0 ? (
          <div className="empty-state">
            <p style={{ marginTop: 0 }}>
              No batch-linked inspections recorded yet.
            </p>
            <p style={{ fontSize: "0.85rem", marginBottom: "1rem" }}>
              Register a produce batch and run a fruit image inspection to track quality metrics here.
            </p>
            <button
              type="button"
              className="btn btn-primary btn-sm"
              onClick={() => onNavigate("batches")}
            >
              Go to Batch Management
            </button>
          </div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Inspected At</th>
                  <th>Batch</th>
                  <th>Fruit</th>
                  <th>Surface Class</th>
                  <th>Confidence</th>
                  <th>Decision Source / Status</th>
                </tr>
              </thead>
              <tbody>
                {summary.recentActivity.map((item) => (
                  <tr key={item.id}>
                    <td>{new Date(item.inspectedAt).toLocaleString()}</td>
                    <td>
                      <strong>{item.batchCode}</strong>
                    </td>
                    <td>{item.predictedFruit}</td>
                    <td>
                      <QualityBadge qualityClass={item.qualityClass} />
                    </td>
                    <td>
                      {item.confidence !== null
                        ? `${(item.confidence * 100).toFixed(1)}%`
                        : "—"}
                    </td>
                    <td>
                      <ReviewStatusBadge
                        needsHumanReview={item.needsHumanReview}
                        inspectorType={item.inspectorType}
                      />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
