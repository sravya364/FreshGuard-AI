import React, { useState } from "react";
import { registerBatch } from "../api/client.js";
import { SUPPORTED_FRUITS } from "../components/StatusBadges.jsx";

const INITIAL_FORM = {
  batch_code: "",
  produce_type: "Banana",
  variety: "",
  origin_location: "",
  quantity_kg: "",
  harvested_at: new Date().toISOString().slice(0, 16),
  actor: "",
  notes: "",
};

export function BatchesPage({
  batches,
  loading,
  error,
  onBatchCreated,
  onInspectBatch,
}) {
  const [form, setForm] = useState(INITIAL_FORM);
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState("");
  const [submitSuccess, setSubmitSuccess] = useState("");
  const [filterProduce, setFilterProduce] = useState("");

  function updateField(name, value) {
    setForm((prev) => ({ ...prev, [name]: value }));
  }

  async function handleSubmit(event) {
    event.preventDefault();
    setSubmitError("");
    setSubmitSuccess("");

    const quantity = Number(form.quantity_kg);
    if (!Number.isFinite(quantity) || quantity <= 0) {
      setSubmitError("Quantity (kg) must be greater than 0.");
      return;
    }

    setSubmitting(true);
    try {
      const payload = {
        batch_code: form.batch_code.trim(),
        produce_type: form.produce_type.trim(),
        variety: form.variety.trim() || null,
        origin_location: form.origin_location.trim(),
        quantity_kg: quantity,
        harvested_at: new Date(form.harvested_at).toISOString(),
        actor: form.actor.trim() || null,
        notes: form.notes.trim() || null,
      };
      const created = await registerBatch(payload);
      setSubmitSuccess(`Batch '${created.batch_code}' registered successfully.`);
      setForm({
        ...INITIAL_FORM,
        harvested_at: new Date().toISOString().slice(0, 16),
      });
      if (onBatchCreated) {
        onBatchCreated();
      }
    } catch (err) {
      setSubmitError(err.message || "Failed to register batch.");
    } finally {
      setSubmitting(false);
    }
  }

  const visibleBatches = filterProduce
    ? batches.filter((b) =>
        b.produce_type.toLowerCase().includes(filterProduce.trim().toLowerCase())
      )
    : batches;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1.25rem" }}>
      <section className="card">
        <div className="card-header">
          <h2 className="card-title">Register New Produce Batch</h2>
        </div>

        <form onSubmit={handleSubmit}>
          <div className="form-grid">
            <div className="field">
              <label htmlFor="batch-code">Batch Code *</label>
              <input
                id="batch-code"
                required
                placeholder="e.g. FG-2026-0042"
                value={form.batch_code}
                onChange={(e) => updateField("batch_code", e.target.value)}
                minLength={2}
                maxLength={64}
              />
            </div>

            <div className="field">
              <label htmlFor="produce-type">Produce Type *</label>
              <select
                id="produce-type"
                value={form.produce_type}
                onChange={(e) => updateField("produce_type", e.target.value)}
              >
                {SUPPORTED_FRUITS.map((fruit) => (
                  <option key={fruit} value={fruit}>
                    {fruit}
                  </option>
                ))}
              </select>
            </div>

            <div className="field">
              <label htmlFor="variety">Variety (Optional)</label>
              <input
                id="variety"
                placeholder="e.g. Cavendish / Roma"
                value={form.variety}
                onChange={(e) => updateField("variety", e.target.value)}
                maxLength={100}
              />
            </div>

            <div className="field">
              <label htmlFor="origin-location">Origin Location *</label>
              <input
                id="origin-location"
                required
                placeholder="e.g. Packing House B"
                value={form.origin_location}
                onChange={(e) => updateField("origin_location", e.target.value)}
                maxLength={255}
              />
            </div>

            <div className="field">
              <label htmlFor="quantity-kg">Quantity (kg) *</label>
              <input
                id="quantity-kg"
                type="number"
                step="0.1"
                min="0.1"
                required
                placeholder="e.g. 250.0"
                value={form.quantity_kg}
                onChange={(e) => updateField("quantity_kg", e.target.value)}
              />
            </div>

            <div className="field">
              <label htmlFor="harvested-at">Harvested At *</label>
              <input
                id="harvested-at"
                type="datetime-local"
                required
                value={form.harvested_at}
                onChange={(e) => updateField("harvested_at", e.target.value)}
              />
            </div>

            <div className="field">
              <label htmlFor="batch-actor">Intake Operator (Optional)</label>
              <input
                id="batch-actor"
                placeholder="e.g. intake-operator-01"
                value={form.actor}
                onChange={(e) => updateField("actor", e.target.value)}
                maxLength={120}
              />
            </div>

            <div className="field">
              <label htmlFor="batch-notes">Notes (Optional)</label>
              <input
                id="batch-notes"
                placeholder="e.g. Pre-cooled lot"
                value={form.notes}
                onChange={(e) => updateField("notes", e.target.value)}
                maxLength={500}
              />
            </div>
          </div>

          {submitError && (
            <div className="banner banner-error" role="alert" style={{ marginTop: "1rem" }}>
              {submitError}
            </div>
          )}
          {submitSuccess && (
            <div className="banner banner-success" role="status" style={{ marginTop: "1rem" }}>
              {submitSuccess}
            </div>
          )}

          <div style={{ marginTop: "1rem" }}>
            <button type="submit" className="btn btn-primary" disabled={submitting}>
              {submitting ? "Registering Batch..." : "Register Produce Batch"}
            </button>
          </div>
        </form>
      </section>

      <section className="card">
        <div className="card-header">
          <h2 className="card-title">Registered Batches ({visibleBatches.length})</h2>
          <div className="field" style={{ minWidth: "200px" }}>
            <input
              type="search"
              aria-label="Filter batches by produce type"
              placeholder="Filter by produce type..."
              value={filterProduce}
              onChange={(e) => setFilterProduce(e.target.value)}
            />
          </div>
        </div>

        {error && (
          <div className="banner banner-error" role="alert">
            {error}
          </div>
        )}

        {loading ? (
          <div className="empty-state">Loading registered batches...</div>
        ) : visibleBatches.length === 0 ? (
          <div className="empty-state">
            No produce batches found. Register a batch above to begin tracking inspections.
          </div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Batch Code</th>
                  <th>Produce</th>
                  <th>Origin</th>
                  <th>Quantity</th>
                  <th>Status</th>
                  <th>Harvested At</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody>
                {visibleBatches.map((batch) => (
                  <tr key={batch.id}>
                    <td>
                      <strong>{batch.batch_code}</strong>
                    </td>
                    <td>
                      {batch.produce_type}
                      {batch.variety ? ` (${batch.variety})` : ""}
                    </td>
                    <td>{batch.origin_location}</td>
                    <td>{batch.quantity_kg} kg</td>
                    <td>
                      <span className="badge badge-info">{batch.status}</span>
                    </td>
                    <td>{new Date(batch.harvested_at).toLocaleString()}</td>
                    <td>
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        onClick={() => onInspectBatch(batch.id)}
                      >
                        Inspect Batch
                      </button>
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
