const DEFAULT_API_BASE_URL = "http://localhost:8000";

export function getApiBaseUrl() {
  const configured = import.meta.env.VITE_API_BASE_URL;
  if (typeof configured === "string" && configured.trim()) {
    return configured.trim().replace(/\/+$/, "");
  }
  return DEFAULT_API_BASE_URL;
}

export class ApiError extends Error {
  constructor(message, status, detail = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

async function parseResponse(response) {
  const contentType = response.headers.get("content-type") || "";
  const isJson = contentType.includes("application/json");
  const payload = isJson ? await response.json() : await response.text();

  if (!response.ok) {
    const detail =
      isJson && payload && typeof payload === "object"
        ? payload.detail || payload.message || JSON.stringify(payload)
        : String(payload || response.statusText);
    throw new ApiError(
      detail || `Request failed with status ${response.status}`,
      response.status,
      detail
    );
  }
  return payload;
}

async function request(path, options = {}) {
  const url = `${getApiBaseUrl()}${path}`;
  try {
    const response = await fetch(url, options);
    return await parseResponse(response);
  } catch (err) {
    if (err instanceof ApiError) {
      throw err;
    }
    throw new ApiError(
      `Unable to reach FreshGuard AI backend (${getApiBaseUrl()}). Verify the FastAPI server is running.`,
      0,
      err?.message || null
    );
  }
}

export function fetchHealth() {
  return request("/health");
}

export function fetchBatches({ skip = 0, limit = 100, produceType = "", status = "" } = {}) {
  const params = new URLSearchParams();
  params.set("skip", String(skip));
  params.set("limit", String(limit));
  if (produceType.trim()) {
    params.set("produce_type", produceType.trim());
  }
  if (status.trim()) {
    params.set("status", status.trim());
  }
  return request(`/api/v1/batches?${params.toString()}`);
}

export function registerBatch(payload) {
  return request("/api/v1/batches", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function fetchInspections({ batchId = "", skip = 0, limit = 200 } = {}) {
  const params = new URLSearchParams();
  params.set("skip", String(skip));
  params.set("limit", String(limit));
  if (batchId) {
    params.set("batch_id", batchId);
  }
  return request(`/api/v1/inspections?${params.toString()}`);
}

export function inspectFruitImage({ file, batchId = "", actor = "" }) {
  const formData = new FormData();
  formData.append("file", file);
  if (batchId) {
    formData.append("batch_id", batchId);
  }
  if (actor && actor.trim()) {
    formData.append("actor", actor.trim());
  }
  return request("/api/v1/inspections", {
    method: "POST",
    body: formData,
  });
}
