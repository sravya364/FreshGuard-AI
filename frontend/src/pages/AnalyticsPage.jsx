import React from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { ScopeLimitationBanner } from "../components/StatusBadges.jsx";

const CONDITION_COLORS = {
  Fresh: "#1f7a4c",
  Spoiled: "#c8333c",
};

const REVIEW_COLORS = {
  "AI Auto-Approved": "#1f7a4c",
  "Needs Human Review": "#d99216",
};

export function AnalyticsPage({ summary, loading, error, onNavigate }) {
  return (
    <div>
      <ScopeLimitationBanner />

      {error && (
        <div className="banner banner-error" role="alert">
          {error}
        </div>
      )}

      {loading ? (
        <div className="card">
          <div className="empty-state">Loading analytics from inspection records...</div>
        </div>
      ) : summary.totalInspections === 0 ? (
        <div className="card">
          <div className="empty-state">
            <h2 style={{ marginTop: 0, fontSize: "1.05rem" }}>No Inspection Data Available Yet</h2>
            <p style={{ maxWidth: "520px", margin: "0.5rem auto 1rem" }}>
              Analytics are computed strictly from real saved inspections returned by the backend.
              Register a batch and run one or more batch-linked fruit inspections to populate charts.
            </p>
            <button
              type="button"
              className="btn btn-primary btn-sm"
              onClick={() => onNavigate("inspect")}
            >
              Inspect a Fruit Batch
            </button>
          </div>
        </div>
      ) : (
        <div style={{ display: "flex", flexDirection: "column", gap: "1.25rem" }}>
          <section className="card">
            <div className="card-header">
              <h2 className="card-title">
                Fruit-Wise Fresh vs. Spoiled Inspections (n={summary.totalInspections})
              </h2>
            </div>
            <div className="chart-box">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={summary.fruitDistribution}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8e4" />
                  <XAxis dataKey="fruit" />
                  <YAxis allowDecimals={false} />
                  <Tooltip />
                  <Legend />
                  <Bar dataKey="fresh" name="Fresh" fill="#1f7a4c" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="spoiled" name="Spoiled" fill="#c8333c" radius={[4, 4, 0, 0]} />
                  <Bar
                    dataKey="needsReview"
                    name="Needs Human Review"
                    fill="#d99216"
                    radius={[4, 4, 0, 0]}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </section>

          <div className="two-col-grid">
            <section className="card">
              <div className="card-header">
                <h2 className="card-title">Fresh vs. Spoiled Classifications</h2>
              </div>
              <div className="chart-box">
                <ResponsiveContainer width="100%" height="100%">
                  <PieChart>
                    <Pie
                      data={summary.conditionBreakdown}
                      dataKey="value"
                      nameKey="name"
                      cx="50%"
                      cy="50%"
                      outerRadius={95}
                      label
                    >
                      {summary.conditionBreakdown.map((entry) => (
                        <Cell
                          key={entry.name}
                          fill={CONDITION_COLORS[entry.name] || "#5c6f65"}
                        />
                      ))}
                    </Pie>
                    <Tooltip />
                    <Legend />
                  </PieChart>
                </ResponsiveContainer>
              </div>
            </section>

            <section className="card">
              <div className="card-header">
                <h2 className="card-title">AI Auto-Approved vs. Human Review</h2>
              </div>
              <div className="chart-box">
                <ResponsiveContainer width="100%" height="100%">
                  <PieChart>
                    <Pie
                      data={summary.reviewStatusBreakdown}
                      dataKey="value"
                      nameKey="name"
                      cx="50%"
                      cy="50%"
                      outerRadius={95}
                      label
                    >
                      {summary.reviewStatusBreakdown.map((entry) => (
                        <Cell
                          key={entry.name}
                          fill={REVIEW_COLORS[entry.name] || "#5c6f65"}
                        />
                      ))}
                    </Pie>
                    <Tooltip />
                    <Legend />
                  </PieChart>
                </ResponsiveContainer>
              </div>
            </section>
          </div>
        </div>
      )}
    </div>
  );
}
