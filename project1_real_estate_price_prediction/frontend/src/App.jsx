import React, { useEffect, useState, useCallback } from "react";
import { api } from "./api/client";
import EDAPage from "./pages/EDAPage.jsx";
import TrainingPage from "./pages/TrainingPage.jsx";
import PredictionPage from "./pages/PredictionPage.jsx";
import AnalyticsPage from "./pages/AnalyticsPage.jsx";

const PAGES = [
  { id: "eda", label: "Розвідка даних", idx: "01" },
  { id: "training", label: "Тренування", idx: "02" },
  { id: "prediction", label: "Прогноз", idx: "03" },
  { id: "analytics", label: "Аналітика", idx: "04" },
];

export default function App() {
  const [page, setPage] = useState("eda");
  const [modelStatus, setModelStatus] = useState({ trained: false });
  const [columns, setColumns] = useState(null);
  const [datasetReady, setDatasetReady] = useState(null);

  const refreshStatus = useCallback(() => {
    api.modelStatus().then(setModelStatus).catch(() => setModelStatus({ trained: false }));
  }, []);

  const refreshColumns = useCallback(async () => {
    try {
      const c = await api.columns();
      setColumns(c);
      setDatasetReady(true);
      return c;
    } catch {
      setColumns(null);
      setDatasetReady(false);
      return null;
    }
  }, []);

  useEffect(() => {
    refreshStatus();
    refreshColumns();
  }, [refreshStatus, refreshColumns]);

  const handleDatasetChanged = useCallback(async () => {
    await refreshColumns();
    refreshStatus();
  }, [refreshColumns, refreshStatus]);

  return (
    <>
    <div className="bg-fx" aria-hidden="true">
      <div className="orb o1" />
      <div className="orb o2" />
      <div className="orb o3" />
    </div>
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">PV</div>
          Property Value Studio
          <small>Прогноз цін нерухомості · POC</small>
        </div>
        <ul className="nav-list">
          {PAGES.map((p) => (
            <li
              key={p.id}
              className={`nav-item ${page === p.id ? "active" : ""}`}
              onClick={() => setPage(p.id)}
            >
              <span className="idx">{p.idx}</span>
              {p.label}
            </li>
          ))}
        </ul>
        <div className="model-badge">
          <div>
            <span className={`dot ${datasetReady ? "on" : "off"}`} />
            датасет: {datasetReady === null ? "…" : datasetReady ? "готовий" : "немає"}
          </div>
          <div style={{ marginTop: 6 }}>
            <span className={`dot ${modelStatus.trained ? "on" : "off"}`} />
            модель: {modelStatus.trained ? modelStatus.model_type : "не натренована"}
          </div>
        </div>
      </aside>

      <main className="main">
        <div key={page} className="page-anim">
        {page === "eda" && (
          <EDAPage datasetReady={datasetReady} onDatasetChanged={handleDatasetChanged} />
        )}
        {page === "training" && (
          <TrainingPage
            columns={columns}
            onTrained={refreshStatus}
            datasetReady={datasetReady}
          />
        )}
        {page === "prediction" && (
          <PredictionPage modelStatus={modelStatus} columns={columns} />
        )}
        {page === "analytics" && (
          <AnalyticsPage modelStatus={modelStatus} columns={columns} />
        )}
        </div>
      </main>
    </div>
    </>
  );
}
