import React, { useCallback, useEffect, useMemo, useState } from "react";
import { fetchBatches, fetchHealth, fetchInspections } from "./api/client.js";
import { AppShell } from "./components/AppShell.jsx";
import { AnalyticsPage } from "./pages/AnalyticsPage.jsx";
import { BatchesPage } from "./pages/BatchesPage.jsx";
import { DashboardPage } from "./pages/DashboardPage.jsx";
import { HistoryPage } from "./pages/HistoryPage.jsx";
import { InspectPage } from "./pages/InspectPage.jsx";
import { summarizeInspections } from "./utils/analytics.js";

export default function App() {
  const [activeTab, setActiveTab] = useState("dashboard");
  const [selectedBatchId, setSelectedBatchId] = useState("");
  const [health, setHealth] = useState(null);
  const [healthError, setHealthError] = useState("");
  const [batches, setBatches] = useState([]);
  const [inspections, setInspections] = useState([]);
  const [loading, setLoading] = useState(true);
  const [dataError, setDataError] = useState("");
  const [refreshSignal, setRefreshSignal] = useState(0);

  const loadAll = useCallback(async () => {
    setLoading(true);
    setDataError("");

    try {
      const healthRes = await fetchHealth();
      setHealth(healthRes);
      setHealthError("");
    } catch (err) {
      setHealth(null);
      setHealthError(err.message || "Health check failed.");
    }

    try {
      const [batchesRes, inspectionsRes] = await Promise.all([
        fetchBatches({ limit: 200 }),
        fetchInspections({ limit: 200 }),
      ]);
      setBatches(batchesRes.items || []);
      setInspections(inspectionsRes.items || []);
    } catch (err) {
      setDataError(err.message || "Failed to fetch batches and inspections.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadAll();
  }, [loadAll, refreshSignal]);

  const summary = useMemo(
    () => summarizeInspections(inspections, batches),
    [inspections, batches]
  );

  function triggerRefresh() {
    setRefreshSignal((n) => n + 1);
  }

  function handleInspectBatch(batchId) {
    setSelectedBatchId(batchId);
    setActiveTab("inspect");
  }

  return (
    <AppShell
      activeTab={activeTab}
      onNavigate={setActiveTab}
      health={health}
      healthError={healthError}
      onRefreshAll={triggerRefresh}
      isRefreshing={loading}
    >
      {activeTab === "dashboard" && (
        <DashboardPage
          summary={summary}
          loading={loading}
          error={dataError}
          onNavigate={setActiveTab}
        />
      )}

      {activeTab === "inspect" && (
        <InspectPage
          batches={batches}
          selectedBatchId={selectedBatchId}
          onSelectBatchId={setSelectedBatchId}
          onInspectionSaved={triggerRefresh}
        />
      )}

      {activeTab === "batches" && (
        <BatchesPage
          batches={batches}
          loading={loading}
          error={dataError}
          onBatchCreated={triggerRefresh}
          onInspectBatch={handleInspectBatch}
        />
      )}

      {activeTab === "history" && (
        <HistoryPage batches={batches} refreshSignal={refreshSignal} />
      )}

      {activeTab === "analytics" && (
        <AnalyticsPage
          summary={summary}
          loading={loading}
          error={dataError}
          onNavigate={setActiveTab}
        />
      )}
    </AppShell>
  );
}
