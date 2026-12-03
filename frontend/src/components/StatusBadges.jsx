import React from "react";

export const SUPPORTED_FRUITS = [
  "Banana",
  "Mango",
  "Tomato",
  "Lemon",
  "Orange",
  "Strawberry",
  "Tamarillo",
  "Lulo",
];

export const DEFAULT_SCOPE_LIMITATION =
  `RGB visual inspection evaluates visible surface appearance only (${SUPPORTED_FRUITS.join(", ")}). It cannot detect internal spoilage, hidden pathogens, or certify food safety.`;

export function QualityBadge({ qualityClass }) {
  const normalized = (qualityClass || "").toLowerCase();
  if (normalized === "fresh") {
    return <span className="badge badge-fresh">Fresh</span>;
  }
  if (normalized === "spoiled") {
    return <span className="badge badge-spoiled">Spoiled</span>;
  }
  return <span className="badge badge-neutral">{qualityClass || "Unknown"}</span>;
}

export function ReviewStatusBadge({ needsHumanReview, inspectorType = "CV_MODEL" }) {
  if (needsHumanReview) {
    return (
      <span className="badge badge-review" title="Flagged by trust threshold or image quality check">
        Needs Human Review
      </span>
    );
  }
  if (inspectorType === "MANUAL") {
    return <span className="badge badge-info">Human Verified</span>;
  }
  return (
    <span className="badge badge-fresh" title="Automated AI prediction above confidence threshold">
      AI Prediction (Auto)
    </span>
  );
}

export function ScopeLimitationBanner({ text = DEFAULT_SCOPE_LIMITATION }) {
  return (
    <div className="banner banner-info" role="note" aria-label="Model scope limitation">
      <strong>Inspection Scope Notice:</strong> {text}
    </div>
  );
}
