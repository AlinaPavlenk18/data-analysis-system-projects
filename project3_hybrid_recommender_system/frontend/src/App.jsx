import React, { useEffect, useState, useCallback } from "react";
import { api } from "./api/client";
import DataPage from "./pages/DataPage.jsx";
import TrainingPage from "./pages/TrainingPage.jsx";
import RecommendPage from "./pages/RecommendPage.jsx";
import ExplorePage from "./pages/ExplorePage.jsx";

const PAGES = [
  { id: "data", label: "Дані", idx: "01" },
  { id: "training", label: "Тренування", idx: "02" },
  { id: "recommend", label: "Рекомендації", idx: "03" },
  { id: "explore", label: "Схожі та карта", idx: "04" },
];

// One-click domain switch in the ribbon; other presets live on the data page.
const QUICK_DOMAINS = [
  { preset: "ml-latest-small", domain: "movies", emoji: "🎬", label: "Фільми", hint: "MovieLens" },
  { preset: "book-crossing", domain: "books", emoji: "📚", label: "Книги", hint: "Book-Crossing" },
];

const fmtInt = (v) => Number(v).toLocaleString("uk-UA");

export default function App() {
  const initialPage = () => {
    const h = window.location.hash.replace("#", "");
    return PAGES.some((p) => p.id === h) ? h : "data";
  };
  const [page, setPageState] = useState(initialPage);
  const setPage = useCallback((id) => {
    setPageState(id);
    window.history.replaceState(null, "", `#${id}`);
  }, []);
  const [modelStatus, setModelStatus] = useState({ trained: false });
  const [source, setSource] = useState(null);
  const [switching, setSwitching] = useState(null);
  const [switchError, setSwitchError] = useState(null);

  const refreshStatus = useCallback(() => {
    api.modelStatus().then(setModelStatus).catch(() => setModelStatus({ trained: false }));
  }, []);

  const refreshSource = useCallback(() => {
    api.dataSource().then(setSource).catch(() => setSource({ loaded: false }));
  }, []);

  useEffect(() => {
    refreshStatus();
    refreshSource();
  }, [refreshStatus, refreshSource]);

  const handleDatasetChanged = useCallback(() => {
    refreshSource();
    refreshStatus();
  }, [refreshSource, refreshStatus]);

  const quickSwitch = async (d) => {
    setSwitching(d.preset);
    setSwitchError(null);
    try {
      await api.loadPreset(d.preset);
      handleDatasetChanged();
      setPage("data");
    } catch (e) {
      setSwitchError(e.message);
    } finally {
      setSwitching(null);
    }
  };

  const datasetReady = source ? source.loaded : null;
  const labels = source?.labels || { item: "товар", items: "товари", category: "категорії" };

  return (
    <>
    <div className="bg-fx" aria-hidden="true">
      <div className="orb o1" />
      <div className="orb o2" />
      <div className="orb o3" />
    </div>
    <div className="app-shell topbar-layout">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">TG</div>
          <div>
            Taste Graph
            <small>Гібридні рекомендації · POC</small>
          </div>
        </div>
        <nav className="pill-nav">
          {PAGES.map((p) => (
            <button key={p.id} className={page === p.id ? "active" : ""} onClick={() => setPage(p.id)}>
              <span className="idx">{p.idx}</span>
              {p.label}
            </button>
          ))}
        </nav>
        <div className="status-chips">
          <span className="status-chip">
            <span className={`dot ${modelStatus.trained ? "on" : "off"}`} />
            {modelStatus.trained ? "модель готова" : "без моделі"}
          </span>
          <span className="status-chip">
            <span className={`dot ${modelStatus.faiss ? "on" : "off"}`} />
            {modelStatus.faiss ? "FAISS" : "numpy"}
          </span>
        </div>
      </header>

      <div className="domain-ribbon">
        <span className="now">
          {datasetReady ? (
            <>Зараз: <b>{source.source}</b> · {fmtInt(source.n_users)} користувачів · {fmtInt(source.n_items)} {labels.items} · {fmtInt(source.n_interactions)} оцінок</>
          ) : datasetReady === false ? "Датасет не обрано" : "…"}
        </span>
        <div className="domain-switch">
          {QUICK_DOMAINS.map((d) => (
            <button
              key={d.preset}
              className={`domain-btn ${source?.source === d.preset ? "active" : ""}`}
              disabled={switching !== null}
              onClick={() => quickSwitch(d)}
            >
              <span className="emoji">{d.emoji}</span>
              <span>
                {switching === d.preset ? "Завантаження…" : d.label}
                <small>{d.hint}</small>
              </span>
            </button>
          ))}
        </div>
      </div>
      {switchError && (
        <div className="main" style={{ paddingBottom: 0 }}>
          <div className="alert error">{switchError}</div>
        </div>
      )}

      <main className="main">
        <div key={page} className="page-anim">
        {page === "data" && (
          <DataPage source={source} labels={labels} onDatasetChanged={handleDatasetChanged} />
        )}
        {page === "training" && (
          <TrainingPage datasetReady={datasetReady} onTrained={refreshStatus} source={source} />
        )}
        {page === "recommend" && <RecommendPage modelStatus={modelStatus} labels={labels} />}
        {page === "explore" && <ExplorePage modelStatus={modelStatus} labels={labels} />}
        </div>
      </main>
    </div>
    </>
  );
}
