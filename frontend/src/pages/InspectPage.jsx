import React, { useEffect, useState } from "react";
import { inspectFruitImage } from "../api/client.js";
import {
  QualityBadge,
  ReviewStatusBadge,
  SUPPORTED_FRUITS,
  ScopeLimitationBanner,
} from "../components/StatusBadges.jsx";

export function InspectPage({
  batches,
  selectedBatchId,
  onSelectBatchId,
  onInspectionSaved,
}) {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [actor, setActor] = useState("");
  const [isDragging, setIsDragging] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  useEffect(() => {
    if (!selectedFile) {
      setPreviewUrl("");
      return undefined;
    }
    const objectUrl = URL.createObjectURL(selectedFile);
    setPreviewUrl(objectUrl);
    return () => URL.revokeObjectURL(objectUrl);
  }, [selectedFile]);

  function handleFileSelected(file) {
    if (!file) return;
    setSelectedFile(file);
    setError("");
    setResult(null);
  }

  async function handleSubmit(event) {
    event.preventDefault();
    if (!selectedFile) {
      setError("Please select a supported fruit image before running inspection.");
      return;
    }

    setSubmitting(true);
    setError("");
    try {
      const response = await inspectFruitImage({
        file: selectedFile,
        batchId: selectedBatchId,
        actor,
      });
      setResult(response);
      if (response.saved_to_batch && onInspectionSaved) {
        onInspectionSaved();
      }
    } catch (err) {
      setResult(null);
      setError(err.message || "Inspection failed.");
    } finally {
      setSubmitting(false);
    }
  }

  const confidencePct = result ? Math.round(result.confidence * 1000) / 10 : 0;
  const thresholdPct = result ? Math.round(result.confidence_threshold * 100) : 75;

  return (
    <div>
      <ScopeLimitationBanner />

      <div className="two-col-grid">
        <section className="card">
          <div className="card-header">
            <h2 className="card-title">Upload Fruit Image</h2>
            <span className="badge badge-neutral" title={SUPPORTED_FRUITS.join(", ")}>
              8 Supported Fruits
            </span>
          </div>

          <p style={{ margin: "0 0 0.85rem", fontSize: "0.84rem", color: "var(--text-secondary)" }}>
            Supported produce: {SUPPORTED_FRUITS.join(", ")}
          </p>

          <form onSubmit={handleSubmit}>
            <div
              className={`dropzone ${isDragging ? "dragging" : ""}`}
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={(e) => {
                e.preventDefault();
                setIsDragging(false);
                const dropped = e.dataTransfer?.files?.[0];
                handleFileSelected(dropped);
              }}
            >
              <label htmlFor="fruit-image-input" style={{ cursor: "pointer", display: "block" }}>
                <strong>Click to choose an image</strong> or drag and drop here
                <div style={{ fontSize: "0.82rem", color: "var(--text-muted)", marginTop: "0.35rem" }}>
                  Supported formats: JPEG, PNG, WEBP (processed in memory; not stored on disk)
                </div>
              </label>
              <input
                id="fruit-image-input"
                type="file"
                accept="image/jpeg,image/png,image/webp"
                style={{ display: "none" }}
                onChange={(e) => handleFileSelected(e.target.files?.[0])}
              />
            </div>

            {previewUrl && (
              <div className="preview-box">
                <img src={previewUrl} alt="Selected produce preview" />
                <div style={{ fontSize: "0.8rem", color: "var(--text-secondary)" }}>
                  {selectedFile?.name} ({Math.round((selectedFile?.size || 0) / 1024)} KB)
                </div>
              </div>
            )}

            <div className="form-grid" style={{ marginTop: "1rem" }}>
              <div className="field">
                <label htmlFor="inspect-batch-select">Link to Produce Batch (Optional)</label>
                <select
                  id="inspect-batch-select"
                  value={selectedBatchId}
                  onChange={(e) => onSelectBatchId(e.target.value)}
                >
                  <option value="">Standalone inspection (not saved to batch)</option>
                  {batches.map((b) => (
                    <option key={b.id} value={b.id}>
                      {b.batch_code} — {b.produce_type} ({b.quantity_kg} kg)
                    </option>
                  ))}
                </select>
              </div>

              <div className="field">
                <label htmlFor="inspect-actor">Operator / Station (Optional)</label>
                <input
                  id="inspect-actor"
                  type="text"
                  placeholder="e.g. qc-station-01"
                  value={actor}
                  onChange={(e) => setActor(e.target.value)}
                  maxLength={120}
                />
              </div>
            </div>

            {error && (
              <div className="banner banner-error" role="alert" style={{ marginTop: "1rem" }}>
                <strong>Validation / Inspection Error:</strong> {error}
              </div>
            )}

            <div style={{ marginTop: "1rem", display: "flex", gap: "0.65rem" }}>
              <button
                type="submit"
                className="btn btn-primary"
                disabled={submitting || !selectedFile}
              >
                {submitting ? "Analyzing Image..." : "Run Quality Inspection"}
              </button>
              {selectedFile && (
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={() => {
                    setSelectedFile(null);
                    setResult(null);
                    setError("");
                  }}
                >
                  Clear
                </button>
              )}
            </div>
          </form>
        </section>

        <section className="card" aria-live="polite">
          <div className="card-header">
            <h2 className="card-title">Inspection Result</h2>
            {result && (
              <ReviewStatusBadge
                needsHumanReview={result.needs_human_review}
                inspectorType="CV_MODEL"
              />
            )}
          </div>

          {!result ? (
            <div className="empty-state">
              Upload a supported fruit image ({SUPPORTED_FRUITS.join(", ")}) and run inspection to
              view AI surface quality classification, confidence, and human-review status.
            </div>
          ) : (
            <div>
              {result.needs_human_review && (
                <div className="banner banner-warning" role="status">
                  <strong>Human Review Required:</strong>{" "}
                  {result.review_reasons?.length > 0
                    ? result.review_reasons.join(" ")
                    : "Prediction flagged for manual verification."}
                </div>
              )}

              {result.saved_to_batch && (
                <div className="banner banner-success">
                  Saved inspection <code>{result.inspection_id}</code> to batch{" "}
                  <code>{result.batch_id}</code>.
                </div>
              )}

              <div className="kpi-grid" style={{ marginBottom: "1rem" }}>
                <div className="card" style={{ padding: "0.9rem" }}>
                  <div className="kpi-label">Predicted Fruit</div>
                  <div className="kpi-value" style={{ fontSize: "1.4rem" }}>
                    {result.predicted_fruit}
                  </div>
                  <div className="kpi-meta">
                    Fruit prob: {(result.fruit_confidence * 100).toFixed(1)}%
                  </div>
                </div>

                <div className="card" style={{ padding: "0.9rem" }}>
                  <div className="kpi-label">Visible Quality Class</div>
                  <div style={{ marginTop: "0.5rem" }}>
                    <QualityBadge qualityClass={result.predicted_quality_class} />
                  </div>
                  <div className="kpi-meta" style={{ marginTop: "0.4rem" }}>
                    Raw label: <code>{result.predicted_class}</code>
                  </div>
                </div>
              </div>

              <div style={{ marginBottom: "1rem" }}>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.86rem" }}>
                  <span>
                    <strong>Model Confidence:</strong> {confidencePct}%
                  </span>
                  <span style={{ color: "var(--text-secondary)" }}>
                    Threshold: {thresholdPct}%
                  </span>
                </div>
                <div className="progress-track">
                  <div
                    className="progress-fill"
                    style={{
                      width: `${Math.min(100, Math.max(0, confidencePct))}%`,
                      backgroundColor: result.needs_human_review
                        ? "#d99216"
                        : "var(--accent-primary)",
                    }}
                  />
                </div>
              </div>

              {result.image_quality_warnings?.length > 0 && (
                <div className="banner banner-warning">
                  <strong>Image Quality Warnings:</strong>
                  <ul style={{ margin: "0.35rem 0 0 1.2rem", padding: 0 }}>
                    {result.image_quality_warnings.map((warning) => (
                      <li key={warning}>{warning}</li>
                    ))}
                  </ul>
                </div>
              )}

              <div style={{ marginBottom: "1rem" }}>
                <h3 style={{ fontSize: "0.9rem", marginBottom: "0.45rem" }}>
                  Class Probability Distribution
                </h3>
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Class</th>
                        <th>Probability</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(result.class_probabilities || {})
                        .sort((a, b) => b[1] - a[1])
                        .map(([clsName, prob]) => (
                          <tr key={clsName}>
                            <td>
                              <code>{clsName}</code>
                            </td>
                            <td>{(prob * 100).toFixed(2)}%</td>
                          </tr>
                        ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <ScopeLimitationBanner text={result.scope_limitation} />
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
