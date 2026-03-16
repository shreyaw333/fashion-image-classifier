import React from "react";

export default function Header({ modelLoaded }) {
  return (
    <header className="header">
      <div className="header-inner">
        <div className="logo">
          <span className="logo-icon">👗</span>
          <span className="logo-text">FashionAI</span>
        </div>
        <div className={`status-badge ${modelLoaded ? "status-ok" : "status-warn"}`}>
          <span className="status-dot" />
          {modelLoaded ? "Model Ready" : "Model Offline"}
        </div>
      </div>
    </header>
  );
}
