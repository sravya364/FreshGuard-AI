/**
 * Pure aggregation utilities computing dashboard KPIs and Recharts series
 * strictly from actual FastAPI backend inspection and batch records.
 */

export function normalizeInspectionRecord(record, batchLookup = {}) {
  const meta = record.extra_metadata || {};
  const batch = record.batch_id ? batchLookup[record.batch_id] : null;

  const predictedFruit =
    meta.predicted_fruit || batch?.produce_type || "Unclassified";
  const qualityClass =
    meta.predicted_quality_class ||
    (record.quality_grade === "FRESH"
      ? "Fresh"
      : record.quality_grade === "SPOILED"
        ? "Spoiled"
        : "Unknown");

  const needsHumanReview =
    typeof meta.needs_human_review === "boolean"
      ? meta.needs_human_review
      : record.quality_grade === "NEEDS_HUMAN_REVIEW";

  const reviewStatus =
    meta.human_review_status ||
    (needsHumanReview ? "NEEDS_HUMAN_REVIEW" : "APPROVED_AUTO");

  const confidence =
    typeof meta.confidence === "number"
      ? meta.confidence
      : typeof record.freshness_score === "number"
        ? record.freshness_score
        : null;

  return {
    id: record.id,
    batchId: record.batch_id,
    batchCode: batch?.batch_code || record.batch_id?.slice(0, 8) || "Standalone",
    batchProduceType: batch?.produce_type || null,
    inspectorType: record.inspector_type || "UNKNOWN",
    inspectorId: record.inspector_id || "—",
    predictedFruit,
    qualityClass,
    predictedClass: meta.predicted_class || "—",
    confidence,
    needsHumanReview,
    reviewStatus,
    reviewReasons: Array.isArray(meta.review_reasons) ? meta.review_reasons : [],
    qualityWarnings: Array.isArray(meta.image_quality_warnings)
      ? meta.image_quality_warnings
      : [],
    scopeLimitation: meta.scope_limitation || "",
    defectNotes: record.defect_notes || "",
    inspectedAt: record.inspected_at || record.created_at,
  };
}

export function summarizeInspections(inspections = [], batches = []) {
  const batchLookup = {};
  for (const b of batches) {
    batchLookup[b.id] = b;
  }

  const normalized = inspections
    .map((rec) => normalizeInspectionRecord(rec, batchLookup))
    .sort((a, b) => new Date(b.inspectedAt) - new Date(a.inspectedAt));

  let freshCount = 0;
  let spoiledCount = 0;
  let humanReviewCount = 0;
  let aiApprovedCount = 0;

  const byFruit = {};

  for (const item of normalized) {
    const fruitKey = item.predictedFruit || "Unclassified";
    if (!byFruit[fruitKey]) {
      byFruit[fruitKey] = {
        fruit: fruitKey,
        total: 0,
        fresh: 0,
        spoiled: 0,
        needsReview: 0,
        approvedAuto: 0,
      };
    }

    byFruit[fruitKey].total += 1;

    if (item.qualityClass.toLowerCase() === "fresh") {
      freshCount += 1;
      byFruit[fruitKey].fresh += 1;
    } else if (item.qualityClass.toLowerCase() === "spoiled") {
      spoiledCount += 1;
      byFruit[fruitKey].spoiled += 1;
    }

    if (item.needsHumanReview) {
      humanReviewCount += 1;
      byFruit[fruitKey].needsReview += 1;
    } else {
      aiApprovedCount += 1;
      byFruit[fruitKey].approvedAuto += 1;
    }
  }

  const totalInspections = normalized.length;
  const fruitDistribution = Object.values(byFruit).sort((a, b) => b.total - a.total);

  return {
    totalInspections,
    totalBatches: batches.length,
    freshCount,
    spoiledCount,
    humanReviewCount,
    aiApprovedCount,
    humanReviewRate:
      totalInspections > 0
        ? Number(((humanReviewCount / totalInspections) * 100).toFixed(1))
        : 0,
    fruitDistribution,
    conditionBreakdown: [
      { name: "Fresh", value: freshCount },
      { name: "Spoiled", value: spoiledCount },
    ].filter((entry) => entry.value > 0),
    reviewStatusBreakdown: [
      { name: "AI Auto-Approved", value: aiApprovedCount },
      { name: "Needs Human Review", value: humanReviewCount },
    ].filter((entry) => entry.value > 0),
    recentActivity: normalized.slice(0, 6),
    normalizedRecords: normalized,
  };
}
