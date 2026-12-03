import React from "react";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App.jsx";

function mockJsonResponse(data, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    statusText: "OK",
    headers: {
      get: (key) => (key.toLowerCase() === "content-type" ? "application/json" : null),
    },
    json: async () => data,
    text: async () => JSON.stringify(data),
  };
}

describe("FreshGuard AI Frontend App", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    if (!URL.createObjectURL) {
      URL.createObjectURL = vi.fn(() => "blob:mock-preview");
    } else {
      vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:mock-preview");
    }
    if (!URL.revokeObjectURL) {
      URL.revokeObjectURL = vi.fn();
    } else {
      vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {});
    }
  });

  it("loads Dashboard KPIs from backend APIs and renders scope notice", async () => {
    const fetchMock = vi.fn(async (url) => {
      if (url.endsWith("/health")) {
        return mockJsonResponse({
          status: "ok",
          service: "FreshGuard AI",
          environment: "development",
          database: "connected",
          vision_model: "loaded",
          vision_model_version: "mobilenet_v3_large_v1",
        });
      }
      if (url.includes("/api/v1/batches")) {
        return mockJsonResponse({
          items: [
            {
              id: "batch-1",
              batch_code: "FG-2026-001",
              produce_type: "Banana",
              variety: "Cavendish",
              origin_location: "Cold Room A",
              quantity_kg: 120,
              harvested_at: "2026-12-01T06:00:00Z",
              status: "REGISTERED",
            },
          ],
          total: 1,
        });
      }
      if (url.includes("/api/v1/inspections")) {
        return mockJsonResponse({
          items: [
            {
              id: "insp-1",
              batch_id: "batch-1",
              inspector_type: "CV_MODEL",
              inspector_id: "mobilenet_v3_large_v1",
              quality_grade: "FRESH",
              freshness_score: 0.99,
              inspected_at: "2026-12-01T09:00:00Z",
              extra_metadata: {
                predicted_fruit: "Banana",
                predicted_quality_class: "Fresh",
                confidence: 0.99,
                needs_human_review: false,
                human_review_status: "APPROVED_AUTO",
                review_reasons: [],
                image_quality_warnings: [],
              },
            },
          ],
          total: 1,
        });
      }
      return mockJsonResponse({}, 404);
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);

    await waitFor(() => {
      expect(screen.getByText(/API Connected/i)).toBeInTheDocument();
    });
    expect(screen.getByText("FG-2026-001")).toBeInTheDocument();
    const scopeNote = screen.getByRole("note", { name: "Model scope limitation" });
    expect(scopeNote).toHaveTextContent(/cannot detect internal spoilage/i);
    expect(scopeNote).toHaveTextContent(/hidden pathogens, or certify food safety/i);
    expect(scopeNote).toHaveTextContent(
      /Banana, Mango, Tomato, Lemon, Orange, Strawberry, Tamarillo, Lulo/i
    );
    expect(
      screen.getAllByText(
        /Banana, Mango, Tomato, Lemon, Orange, Strawberry, Tamarillo, Lulo/i
      ).length
    ).toBeGreaterThanOrEqual(2);
    expect(screen.getByText("AI Prediction (Auto)")).toBeInTheDocument();
  });

  it("submits an image inspection and displays quality warnings + human review status", async () => {
    const fetchMock = vi.fn(async (url, opts) => {
      if (url.endsWith("/health")) {
        return mockJsonResponse({
          status: "ok",
          service: "FreshGuard AI",
          environment: "development",
          database: "connected",
          vision_model: "loaded",
          vision_model_version: "mobilenet_v3_large_v1",
        });
      }
      if (url.includes("/api/v1/batches")) {
        return mockJsonResponse({ items: [], total: 0 });
      }
      if (url.includes("/api/v1/inspections") && opts?.method === "POST") {
        return mockJsonResponse({
          inspection_id: null,
          batch_id: null,
          saved_to_batch: false,
          model_version: "mobilenet_v3_large_v1",
          predicted_fruit: "Mango",
          predicted_quality_class: "Spoiled",
          predicted_class: "mango_spoiled",
          confidence: 0.68,
          fruit_confidence: 0.85,
          confidence_threshold: 0.75,
          needs_human_review: true,
          human_review_status: "NEEDS_HUMAN_REVIEW",
          review_reasons: ["Model confidence (0.680) is below threshold (0.750)."],
          image_quality_warnings: ["Image is very dark; human review may be needed."],
          image_metadata: { format: "JPEG", width: 224, height: 224 },
          class_probabilities: { mango_spoiled: 0.68, mango_fresh: 0.17 },
          scope_limitation:
            "RGB visual inspection evaluates visible surface appearance only. It cannot detect internal spoilage, hidden pathogens, or certify food safety.",
        });
      }
      return mockJsonResponse({ items: [], total: 0 });
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: "Fruit Inspection" }));

    const fileInput = document.getElementById("fruit-image-input");
    const fakeFile = new File(["jpegbytes"], "mango.jpg", { type: "image/jpeg" });
    fireEvent.change(fileInput, { target: { files: [fakeFile] } });

    fireEvent.click(screen.getByRole("button", { name: "Run Quality Inspection" }));

    await waitFor(() => {
      expect(screen.getByText("Needs Human Review")).toBeInTheDocument();
    });
    expect(screen.getByText("Mango")).toBeInTheDocument();
    expect(screen.getByText("Spoiled")).toBeInTheDocument();
    expect(screen.getByText(/Image is very dark/i)).toBeInTheDocument();
    expect(screen.getByText(/below threshold/i)).toBeInTheDocument();
  });

  it("renders empty analytics state honestly when no inspections exist", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url) => {
        if (url.endsWith("/health")) {
          return mockJsonResponse({
            status: "ok",
            service: "FreshGuard AI",
            environment: "development",
            database: "connected",
            vision_model: "loaded",
          });
        }
        return mockJsonResponse({ items: [], total: 0 });
      })
    );

    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: "Analytics" }));

    await waitFor(() => {
      expect(screen.getByText(/No Inspection Data Available Yet/i)).toBeInTheDocument();
    });
  });

  it("exposes all 8 fruit options in Batch Management and registers new produce batches", async () => {
    const fetchMock = vi.fn(async (url, opts) => {
      if (url.endsWith("/health")) {
        return mockJsonResponse({
          status: "ok",
          service: "FreshGuard AI",
          environment: "development",
          database: "connected",
          vision_model: "loaded",
          vision_model_version: "mobilenet_v3_large_v2",
        });
      }
      if (url.includes("/api/v1/batches") && opts?.method === "POST") {
        const sent = JSON.parse(opts.body);
        return mockJsonResponse(
          {
            id: "batch-lulo-1",
            batch_code: sent.batch_code,
            produce_type: sent.produce_type,
            variety: sent.variety,
            origin_location: sent.origin_location,
            quantity_kg: sent.quantity_kg,
            harvested_at: sent.harvested_at,
            status: "REGISTERED",
          },
          201
        );
      }
      return mockJsonResponse({ items: [], total: 0 });
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: "Batch Management" }));

    const produceSelect = await screen.findByLabelText("Produce Type *");
    const optionValues = Array.from(produceSelect.querySelectorAll("option")).map(
      (opt) => opt.value
    );
    expect(optionValues).toEqual([
      "Banana",
      "Mango",
      "Tomato",
      "Lemon",
      "Orange",
      "Strawberry",
      "Tamarillo",
      "Lulo",
    ]);

    fireEvent.change(screen.getByLabelText(/Batch Code/i), {
      target: { value: "FG-2026-LULO" },
    });
    fireEvent.change(produceSelect, { target: { value: "Lulo" } });
    fireEvent.change(screen.getByLabelText(/Origin Location/i), {
      target: { value: "Andes Packing House" },
    });
    fireEvent.change(screen.getByLabelText(/Quantity/i), {
      target: { value: "85" },
    });

    fireEvent.click(screen.getByRole("button", { name: "Register Produce Batch" }));

    await waitFor(() => {
      expect(screen.getByText(/FG-2026-LULO.*registered successfully/i)).toBeInTheDocument();
    });
  });

  it("displays 8-fruit inspection guidance and renders newly added v2 fruit predictions dynamically", async () => {
    const fetchMock = vi.fn(async (url, opts) => {
      if (url.endsWith("/health")) {
        return mockJsonResponse({
          status: "ok",
          service: "FreshGuard AI",
          environment: "development",
          database: "connected",
          vision_model: "loaded",
          vision_model_version: "mobilenet_v3_large_v2",
        });
      }
      if (url.includes("/api/v1/inspections") && opts?.method === "POST") {
        return mockJsonResponse({
          inspection_id: null,
          batch_id: null,
          saved_to_batch: false,
          model_version: "mobilenet_v3_large_v2",
          predicted_fruit: "Strawberry",
          predicted_quality_class: "Fresh",
          predicted_class: "strawberry_fresh",
          confidence: 0.96,
          fruit_confidence: 0.98,
          confidence_threshold: 0.75,
          needs_human_review: false,
          human_review_status: "APPROVED_AUTO",
          review_reasons: [],
          image_quality_warnings: [],
          image_metadata: { format: "JPEG", width: 224, height: 224 },
          class_probabilities: {
            strawberry_fresh: 0.96,
            strawberry_spoiled: 0.02,
            tamarillo_fresh: 0.01,
            lemon_fresh: 0.005,
            lulo_fresh: 0.005,
          },
          scope_limitation:
            "RGB visual inspection evaluates visible surface appearance only (Banana, Mango, Tomato, Lemon, Orange, Strawberry, Tamarillo, Lulo). It cannot detect internal spoilage, hidden pathogens, or certify food safety.",
        });
      }
      return mockJsonResponse({ items: [], total: 0 });
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: "Fruit Inspection" }));

    expect(screen.getByText("8 Supported Fruits")).toBeInTheDocument();
    expect(
      screen.getByText(
        /Upload a supported fruit image \(Banana, Mango, Tomato, Lemon, Orange, Strawberry, Tamarillo, Lulo\)/i
      )
    ).toBeInTheDocument();
    expect(screen.queryByText(/Banana, Mango, or Tomato/i)).not.toBeInTheDocument();

    const fileInput = document.getElementById("fruit-image-input");
    const fakeFile = new File(["jpegbytes"], "strawberry.jpg", { type: "image/jpeg" });
    fireEvent.change(fileInput, { target: { files: [fakeFile] } });
    fireEvent.click(screen.getByRole("button", { name: "Run Quality Inspection" }));

    await waitFor(() => {
      expect(screen.getByText("Strawberry")).toBeInTheDocument();
    });
    expect(screen.getAllByText("strawberry_fresh").length).toBeGreaterThanOrEqual(2);
    expect(screen.getByText("AI Prediction (Auto)")).toBeInTheDocument();
    expect(screen.getByText("96.00%")).toBeInTheDocument();
  });
});
