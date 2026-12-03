import { describe, expect, it } from "vitest";
import { summarizeInspections } from "../utils/analytics.js";

describe("summarizeInspections", () => {
  it("returns zeroed stats and empty arrays when backend has no inspections", () => {
    const result = summarizeInspections([], []);
    expect(result.totalInspections).toBe(0);
    expect(result.freshCount).toBe(0);
    expect(result.spoiledCount).toBe(0);
    expect(result.humanReviewCount).toBe(0);
    expect(result.fruitDistribution).toEqual([]);
    expect(result.conditionBreakdown).toEqual([]);
    expect(result.reviewStatusBreakdown).toEqual([]);
  });

  it("computes fruit distribution, condition counts, and human-review stats from real records", () => {
    const batches = [
      { id: "b1", batch_code: "FG-001", produce_type: "Banana" },
      { id: "b2", batch_code: "FG-002", produce_type: "Tomato" },
    ];
    const inspections = [
      {
        id: "i1",
        batch_id: "b1",
        inspector_type: "CV_MODEL",
        quality_grade: "FRESH",
        freshness_score: 0.98,
        inspected_at: "2026-12-01T10:00:00Z",
        extra_metadata: {
          predicted_fruit: "Banana",
          predicted_quality_class: "Fresh",
          confidence: 0.98,
          needs_human_review: false,
          human_review_status: "APPROVED_AUTO",
        },
      },
      {
        id: "i2",
        batch_id: "b2",
        inspector_type: "CV_MODEL",
        quality_grade: "NEEDS_HUMAN_REVIEW",
        freshness_score: 0.62,
        inspected_at: "2026-12-01T11:00:00Z",
        extra_metadata: {
          predicted_fruit: "Tomato",
          predicted_quality_class: "Spoiled",
          confidence: 0.62,
          needs_human_review: true,
          human_review_status: "NEEDS_HUMAN_REVIEW",
        },
      },
    ];

    const summary = summarizeInspections(inspections, batches);
    expect(summary.totalInspections).toBe(2);
    expect(summary.totalBatches).toBe(2);
    expect(summary.freshCount).toBe(1);
    expect(summary.spoiledCount).toBe(1);
    expect(summary.humanReviewCount).toBe(1);
    expect(summary.aiApprovedCount).toBe(1);
    expect(summary.humanReviewRate).toBe(50);
    expect(summary.recentActivity[0].batchCode).toBe("FG-002");
    expect(summary.fruitDistribution).toHaveLength(2);
  });
});
