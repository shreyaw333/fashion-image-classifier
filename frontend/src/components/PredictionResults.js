import React from "react";

const CLASS_EMOJIS = {
  "T-shirt/top": "👕",
  Trouser: "👖",
  Pullover: "🧥",
  Dress: "👗",
  Coat: "🧣",
  Sandal: "👡",
  Shirt: "👔",
  Sneaker: "👟",
  Bag: "👜",
  "Ankle boot": "🥾",
};

function ConfidenceBar({ label, confidence, isTop }) {
  const pct = Math.round(confidence * 100);
  return (
    <div className={`prediction-row ${isTop ? "prediction-row--top" : ""}`}>
      <div className="prediction-label">
        <span className="prediction-emoji">{CLASS_EMOJIS[label] || "🎽"}</span>
        <span className="prediction-name">{label}</span>
        <span className="prediction-pct">{pct}%</span>
      </div>
      <div className="bar-track">
        <div
          className={`bar-fill ${isTop ? "bar-fill--top" : ""}`}
          style={{ width: `${pct}%`, transition: "width 0.6s ease" }}
        />
      </div>
    </div>
  );
}

export default function PredictionResults({ result, error }) {
  if (error) {
    return (
      <div className="results-card results-card--error">
        <p className="error-icon">⚠️</p>
        <p className="error-text">{error}</p>
      </div>
    );
  }

  if (!result) return null;

  return (
    <div className="results-card">
      <div className="results-header">
        <div>
          <h2 className="results-title">
            {CLASS_EMOJIS[result.top_prediction] || "🎽"} {result.top_prediction}
          </h2>
          <p className="results-subtitle">
            {Math.round(result.confidence * 100)}% confident
          </p>
        </div>
        <div className="confidence-badge">
          {Math.round(result.confidence * 100)}%
        </div>
      </div>

      <div className="bars-section">
        <p className="bars-label">Top predictions</p>
        {result.predictions.map((p, i) => (
          <ConfidenceBar
            key={p.class}
            label={p.class}
            confidence={p.confidence}
            isTop={i === 0}
          />
        ))}
      </div>
    </div>
  );
}
