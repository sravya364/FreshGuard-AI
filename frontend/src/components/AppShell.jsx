import React, { useState } from "react";
import { SUPPORTED_FRUITS } from "./StatusBadges.jsx";

const NAV_ITEMS = [
  { id: "dashboard", label: "Dashboard Home", short: "Home" },
  { id: "inspect", label: "Fruit Inspection", short: "Inspect" },
  { id: "batches", label: "Batch Management", short: "Batches" },
  { id: "history", label: "Inspection History", short: "History" },
  { id: "analytics", label: "Analytics", short: "Analytics" },
];

export function AppShell({
  activeTab,
  onNavigate,
  health,
  healthError,
  onRefreshAll,
  isRefreshing,
  children,
}) {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const activeNav = NAV_ITEMS.find((item) => item.id === activeTab) || NAV_ITEMS[0];

  function handleSelect(tabId) {
    onNavigate(tabId);
    setMobileMenuOpen(false);
  }

  let healthBadge = <span className="badge badge-neutral">Checking API...</span>;
  if (healthError) {
    healthBadge = <span className="badge badge-spoiled">API Offline</span>;
  } else if (health) {
    if (health.status === "ok" && health.vision_model === "loaded") {
      healthBadge = (
        <span className="badge badge-fresh">
          API Connected · {health.vision_model_version || "CV Ready"}
        </span>
      );
    } else {
      healthBadge = (
        <span className="badge badge-review">
          API Degraded · DB: {health.database} · CV: {health.vision_model}
        </span>
      );
    }
  }

  return (
    <div className="app-shell">
      <div
        className={`mobile-backdrop ${mobileMenuOpen ? "open" : ""}`}
        onClick={() => setMobileMenuOpen(false)}
      />

      <aside className={`sidebar ${mobileMenuOpen ? "open" : ""}`} aria-label="Primary navigation">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">
            FG
          </div>
          <div>
            <p className="brand-title">FreshGuard AI</p>
            <p className="brand-subtitle">Quality & Waste Prevention</p>
          </div>
        </div>

        <nav className="nav-list">
          {NAV_ITEMS.map((item) => (
            <button
              key={item.id}
              type="button"
              className={`nav-item ${activeTab === item.id ? "active" : ""}`}
              onClick={() => handleSelect(item.id)}
              aria-current={activeTab === item.id ? "page" : undefined}
            >
              <span>{item.label}</span>
            </button>
          ))}
        </nav>

        <div className="sidebar-footer">
          <div>Supported produce: {SUPPORTED_FRUITS.join(", ")}</div>
          <div style={{ marginTop: "0.3rem", opacity: 0.85 }}>
            Human review required below confidence threshold.
          </div>
        </div>
      </aside>

      <div className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            <button
              type="button"
              className="menu-toggle"
              onClick={() => setMobileMenuOpen((prev) => !prev)}
              aria-label="Toggle navigation menu"
            >
              Menu
            </button>
            <h1 className="page-heading">{activeNav.label}</h1>
          </div>

          <div className="topbar-status">
            {healthBadge}
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={onRefreshAll}
              disabled={isRefreshing}
            >
              {isRefreshing ? "Refreshing..." : "Refresh Data"}
            </button>
          </div>
        </header>

        <main className="content-container">{children}</main>
      </div>
    </div>
  );
}
