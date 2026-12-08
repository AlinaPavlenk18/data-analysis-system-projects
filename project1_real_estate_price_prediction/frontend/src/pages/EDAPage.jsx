import React, { useEffect, useState } from "react";
import { api } from "../api/client";
import Plot from "../components/Plot.jsx";
import MetricCard from "../components/MetricCard.jsx";

const SOURCE_TABS = [
  { id: "synthetic", label: "Синтетичний", hint: "Згенерувати" },
  { id: "kaggle", label: "Kaggle", hint: "Пресети / посилання" },
  { id: "custom", label: "Свій файл", hint: "CSV або URL" },
];

export default function EDAPage({ datasetReady, onDatasetChanged }) {
  const [overview, setOverview] = useState(null);
  const [missing, setMissing] = useState([]);
  const [outliers, setOutliers] = useState([]);
  const [corr, setCorr] = useState(null);
  const [pca, setPca] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [sourceInfo, setSourceInfo] = useState(null);
  const [showPicker, setShowPicker] = useState(false);

  const loadAll = () => {
    setLoading(true);
    setError(null);
    Promise.all([
      api.edaOverview(),
      api.edaMissing(),
      api.edaOutliers(1.5),
      api.edaCorrelation(),
      api.edaPca(5),
      api.dataSource().catch(() => null),
    ])
      .then(([ov, ms, out, cr, pc, src]) => {
        setOverview(ov);
        setMissing(ms);
        setOutliers(out);
        setCorr(cr);
        setPca(pc);
        setSourceInfo(src);
      })
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    if (datasetReady) {
      loadAll();
      setShowPicker(false);
    } else if (datasetReady === false) {
      setShowPicker(true);
      setOverview(null);
    }
  }, [datasetReady]);

  const afterLoad = async () => {
    await onDatasetChanged?.();
    setShowPicker(false);
    loadAll();
  };

  const needsPicker = datasetReady === false || showPicker;

  return (
    <>
      <PageHeader />

      {datasetReady && !showPicker && (
        <div className="source-bar">
          <div>
            <span className="source-bar-label">Активний датасет</span>
            <strong>{sourceLabel(sourceInfo)}</strong>
            {overview && (
              <span className="source-bar-meta">
                {overview.n_rows.toLocaleString()} рядків · {overview.n_cols} колонок
              </span>
            )}
          </div>
          <button type="button" className="btn secondary" onClick={() => setShowPicker(true)}>
            Змінити джерело
          </button>
        </div>
      )}

      {needsPicker && (
        <DatasetPicker
          loading={loading}
          error={error}
          setError={setError}
          setLoading={setLoading}
          onLoaded={afterLoad}
          onCancel={datasetReady ? () => setShowPicker(false) : null}
        />
      )}

      {error && !needsPicker && <div className="alert error">{error}</div>}

      {datasetReady && !showPicker && overview && (
        <>
          <div className="card">
            <h2>Огляд датасету</h2>
            <div className="grid-4">
              <MetricCard label="рядків" value={overview.n_rows.toLocaleString()} />
              <MetricCard label="колонок" value={overview.n_cols} />
              <MetricCard label="числових ознак" value={overview.numeric_cols.length} />
              <MetricCard label="категоріальних ознак" value={overview.categorical_cols.length} />
            </div>
          </div>

          <div className="grid-2">
            <div className="card">
              <h2>Пропущені значення</h2>
              {missing.length === 0 ? (
                <p className="loading-text">Пропущених значень не знайдено.</p>
              ) : (
                <>
                  <div className="table-wrap" style={{ maxHeight: 220, marginBottom: 12 }}>
                    <table>
                      <thead>
                        <tr><th>колонка</th><th>к-сть</th><th>%</th></tr>
                      </thead>
                      <tbody>
                        {missing.map((m) => (
                          <tr key={m.column}>
                            <td>{m.column}</td>
                            <td className="num">{m.missing_count}</td>
                            <td className="num">{m.missing_pct.toFixed(2)}%</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  <Plot
                    data={[{
                      x: missing.map((m) => m.missing_pct),
                      y: missing.map((m) => m.column),
                      type: "bar",
                      orientation: "h",
                    }]}
                    layout={{ height: 260, yaxis: { automargin: true } }}
                    style={{ height: 260 }}
                  />
                  <p className="loading-text">
                    Пропуски заповнюються автоматично в пайплайні: медіаною (числові) / модою (категоріальні).
                  </p>
                </>
              )}
            </div>

            <div className="card">
              <h2>Викиди (IQR метод)</h2>
              <div className="table-wrap" style={{ maxHeight: 320 }}>
                <table>
                  <thead>
                    <tr><th>колонка</th><th>межі (IQR×1.5)</th><th>к-сть викидів</th><th>%</th></tr>
                  </thead>
                  <tbody>
                    {outliers.map((o) => (
                      <tr key={o.column}>
                        <td>{o.column}</td>
                        <td className="num">[{fmt(o.lower_bound)}, {fmt(o.upper_bound)}]</td>
                        <td className="num">{o.outlier_count}</td>
                        <td className="num">{o.outlier_pct.toFixed(2)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="loading-text">
                Обробка викидів обирається на сторінці «Тренування» (обрізання / видалення, лише train-частина).
              </p>
            </div>
          </div>

          <OutlierTreatment columns={overview?.numeric_cols || []} />
          <StaticReport />

          {corr && (
            <div className="card">
              <h2>Кореляційна матриця (числові ознаки)</h2>
              <Plot
                data={[{
                  z: corr.matrix,
                  x: corr.columns,
                  y: corr.columns,
                  type: "heatmap",
                  colorscale: [[0, "#f472b6"], [0.5, "#12152b"], [1, "#8b5cf6"]],
                  zmin: -1,
                  zmax: 1,
                }]}
                layout={{ height: 620, margin: { l: 140, r: 20, t: 20, b: 140 } }}
                style={{ height: 620 }}
              />
            </div>
          )}

          {pca && (
            <div className="grid-2">
              <div className="card">
                <h2>PCA — пояснена дисперсія</h2>
                <Plot
                  data={[{
                    x: pca.explained_variance_ratio.map((_, i) => `PC${i + 1}`),
                    y: pca.explained_variance_ratio.map((v) => v * 100),
                    type: "bar",
                    name: "по компоненті",
                  }, {
                    x: pca.explained_variance_ratio.map((_, i) => `PC${i + 1}`),
                    y: pca.cumulative_variance_ratio.map((v) => v * 100),
                    type: "scatter",
                    mode: "lines+markers",
                    name: "накопичено",
                    yaxis: "y",
                  }]}
                  layout={{ height: 320, yaxis: { title: "% дисперсії" } }}
                  style={{ height: 320 }}
                />
              </div>
              <div className="card">
                <h2>PCA — PC1 vs PC2 (вибірка)</h2>
                <Plot
                  data={[{
                    x: pca.scores_sample.map((r) => r[0]),
                    y: pca.scores_sample.map((r) => r[1]),
                    mode: "markers",
                    type: "scattergl",
                    marker: { size: 5, opacity: 0.55, color: "#22d3ee" },
                  }]}
                  layout={{ height: 320, xaxis: { title: "PC1" }, yaxis: { title: "PC2" } }}
                  style={{ height: 320 }}
                />
              </div>
            </div>
          )}
        </>
      )}

      {loading && datasetReady && !showPicker && (
        <p className="loading-text">Оновлення EDA…</p>
      )}
    </>
  );
}

function DatasetPicker({ loading, error, setError, setLoading, onLoaded, onCancel }) {
  const [tab, setTab] = useState("kaggle");
  const [genN, setGenN] = useState(20000);
  const [presets, setPresets] = useState([]);
  const [selectedPreset, setSelectedPreset] = useState(null);
  const [kaggleLink, setKaggleLink] = useState("");
  const [customUrl, setCustomUrl] = useState("");
  const [customFile, setCustomFile] = useState(null);

  useEffect(() => {
    api.kagglePresets()
      .then((r) => {
        setPresets(r.presets || []);
        if (r.presets?.[0]) setSelectedPreset(r.presets[0].id);
      })
      .catch(() => setPresets([]));
  }, []);

  const run = async (fn) => {
    setLoading(true);
    setError(null);
    try {
      await fn();
      await onLoaded();
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  const handleGenerate = () =>
    run(() => api.generateData(Number(genN), 42));

  const handleKagglePreset = () => {
    const preset = presets.find((p) => p.id === selectedPreset);
    if (!preset) return;
    return run(() => api.loadKaggle({ dataset_slug: preset.slug, kind: preset.kind }));
  };

  const handleKaggleLink = () => {
    const raw = kaggleLink.trim();
    if (!raw) return;
    return run(() => api.loadKaggle({ url: raw }));
  };

  const handleCustomUrl = () => {
    const raw = customUrl.trim();
    if (!raw) return;
    return run(() => api.loadUrl(raw));
  };

  const handleUpload = () => {
    if (!customFile) return;
    return run(() => api.uploadDataset(customFile));
  };

  return (
    <div className="card dataset-picker">
      <div className="dataset-picker-head">
        <div>
          <h2 style={{ marginBottom: 4 }}>Джерело даних</h2>
          <p className="loading-text" style={{ margin: 0 }}>
            Оберіть синтетику, один із датасетів з Kaggle, або свій CSV / пряме посилання.
          </p>
        </div>
        {onCancel && (
          <button type="button" className="btn secondary" onClick={onCancel} disabled={loading}>
            Скасувати
          </button>
        )}
      </div>

      <div className="source-tabs" role="tablist">
        {SOURCE_TABS.map((t) => (
          <button
            key={t.id}
            type="button"
            role="tab"
            aria-selected={tab === t.id}
            className={`source-tab ${tab === t.id ? "active" : ""}`}
            onClick={() => setTab(t.id)}
          >
            <span className="source-tab-label">{t.label}</span>
            <span className="source-tab-hint">{t.hint}</span>
          </button>
        ))}
      </div>

      {tab === "synthetic" && (
        <div className="source-panel">
          <p>
            Штучно згенерований датасет нерухомості США (~20k рядків за замовчуванням) з
            локаційними, структурними та ринковими ознаками — зручно для швидкого POC без Kaggle.
          </p>
          <div className="field" style={{ maxWidth: 280 }}>
            <label>Кількість об'єктів</label>
            <input
              type="number"
              min={500}
              max={100000}
              step={500}
              value={genN}
              onChange={(e) => setGenN(e.target.value)}
            />
          </div>
          <button className="btn" onClick={handleGenerate} disabled={loading}>
            {loading ? "Генерація…" : "Згенерувати датасет"}
          </button>
        </div>
      )}

      {tab === "kaggle" && (
        <div className="source-panel">
          <p>
            Публічні датасети з Kaggle. Потрібні credentials
            <code className="inline-code">~/.kaggle/kaggle.json</code>
            або змінні <code className="inline-code">KAGGLE_USERNAME</code> /
            <code className="inline-code">KAGGLE_KEY</code>.
          </p>

          <div className="preset-grid">
            {presets.map((p) => (
              <label
                key={p.id}
                className={`preset-card ${selectedPreset === p.id ? "selected" : ""}`}
              >
                <input
                  type="radio"
                  name="kaggle-preset"
                  checked={selectedPreset === p.id}
                  onChange={() => setSelectedPreset(p.id)}
                />
                <div>
                  <div className="preset-title">{p.label}</div>
                  <div className="preset-desc">{p.description}</div>
                  <a
                    className="preset-link"
                    href={p.url}
                    target="_blank"
                    rel="noreferrer"
                    onClick={(e) => e.stopPropagation()}
                  >
                    відкрити на Kaggle ↗
                  </a>
                </div>
              </label>
            ))}
          </div>

          <button
            className="btn"
            onClick={handleKagglePreset}
            disabled={loading || !selectedPreset}
            style={{ marginTop: 8 }}
          >
            {loading ? "Завантаження з Kaggle…" : "Завантажити обраний датасет"}
          </button>

          <div className="divider-or"><span>або власне посилання / slug</span></div>

          <div className="field">
            <label>URL або owner/slug</label>
            <input
              type="text"
              placeholder="https://www.kaggle.com/datasets/… або owner/dataset-name"
              value={kaggleLink}
              onChange={(e) => setKaggleLink(e.target.value)}
            />
          </div>
          <button
            className="btn secondary"
            onClick={handleKaggleLink}
            disabled={loading || !kaggleLink.trim()}
          >
            {loading ? "Завантаження…" : "Завантажити за посиланням"}
          </button>
        </div>
      )}

      {tab === "custom" && (
        <div className="source-panel">
          <p>
            Завантажте CSV з колонкою <code className="inline-code">price</code>
            {" "}(або SalePrice / Price — система перейменує автоматично), або вставте
            пряме посилання на CSV / ZIP.
          </p>

          <div className="custom-split">
            <div className="custom-block">
              <h3>Файл з диска</h3>
              <input
                type="file"
                accept=".csv,.zip"
                onChange={(e) => setCustomFile(e.target.files?.[0] || null)}
              />
              <button
                className="btn"
                onClick={handleUpload}
                disabled={!customFile || loading}
                style={{ marginTop: 12 }}
              >
                {loading ? "Завантаження…" : "Завантажити CSV"}
              </button>
            </div>
            <div className="custom-block">
              <h3>Пряме посилання</h3>
              <div className="field">
                <label>URL на CSV / ZIP</label>
                <input
                  type="url"
                  placeholder="https://…/train.csv"
                  value={customUrl}
                  onChange={(e) => setCustomUrl(e.target.value)}
                />
              </div>
              <button
                className="btn secondary"
                onClick={handleCustomUrl}
                disabled={loading || !customUrl.trim()}
              >
                {loading ? "Завантаження…" : "Завантажити з URL"}
              </button>
            </div>
          </div>
        </div>
      )}

      {error && <div className="alert error" style={{ marginTop: 16 }}>{error}</div>}
    </div>
  );
}

function OutlierTreatment({ columns }) {
  const cols = columns.filter((c) => c !== "property_id");
  const [column, setColumn] = useState("price");
  const [mult, setMult] = useState(1.5);
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    if (!cols.length) return;
    const col = cols.includes(column) ? column : cols[0];
    setError(null);
    api.edaOutlierTreatment(col, mult).then(setData).catch((e) => setError(e.message));
  }, [column, mult, cols.length]);

  const variants = [
    ["original", "Оригінал"],
    ["removed", "Видалення"],
    ["clipped", "Обрізання"],
  ];

  return (
    <div className="card">
      <h2>Обробка викидів: порівняння методів</h2>
      <div className="two-col-form">
        <div className="field">
          <label>Колонка</label>
          <select value={column} onChange={(e) => setColumn(e.target.value)}>
            {cols.map((c) => <option key={c} value={c}>{c}</option>)}
          </select>
        </div>
        <div className="field">
          <label>Множник IQR (k): {Number(mult).toFixed(1)}</label>
          <input type="range" min="1" max="3" step="0.5" value={mult} onChange={(e) => setMult(e.target.value)} />
        </div>
      </div>
      {error && <div className="alert error">{error}</div>}
      {data && (
        <>
          <p className="loading-text" style={{ marginBottom: 10 }}>
            Межі [{fmt(data.lower_bound)}, {fmt(data.upper_bound)}] · викидів: {data.n_outliers}
          </p>
          <Plot
            data={variants.map(([k, name]) => ({ y: data.samples[k], type: "box", name, boxpoints: "outliers", marker: { size: 3 } }))}
            layout={{ height: 320, showlegend: false }}
            style={{ height: 320 }}
          />
          <div className="table-wrap" style={{ marginTop: 12 }}>
            <table>
              <thead>
                <tr><th>метод</th><th>n</th><th>mean</th><th>median</th><th>std</th><th>min</th><th>max</th><th>skew</th></tr>
              </thead>
              <tbody>
                {variants.map(([k, name]) => {
                  const st = data.stats[k];
                  return (
                    <tr key={k}>
                      <td>{name}</td>
                      <td className="num">{st.count}</td>
                      <td className="num">{fmt(st.mean)}</td>
                      <td className="num">{fmt(st.median)}</td>
                      <td className="num">{fmt(st.std)}</td>
                      <td className="num">{fmt(st.min)}</td>
                      <td className="num">{fmt(st.max)}</td>
                      <td className="num">{st.skew.toFixed(2)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}

function StaticReport() {
  const [charts, setCharts] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const load = () => {
    setLoading(true);
    setError(null);
    api.edaReport().then(setCharts).catch((e) => setError(e.message)).finally(() => setLoading(false));
  };

  return (
    <div className="card">
      <h2>Статичний звіт (Matplotlib + Seaborn)</h2>
      <div className="btn-row" style={{ marginBottom: 14 }}>
        <button className="btn secondary" onClick={load} disabled={loading}>
          {loading ? "Генерація…" : charts ? "Оновити звіт" : "Згенерувати звіт"}
        </button>
      </div>
      {error && <div className="alert error">{error}</div>}
      {charts && (
        <div className="grid-2">
          {charts.map((c) => (
            <figure key={c.title} style={{ margin: 0 }}>
              <img src={`data:image/png;base64,${c.image}`} alt={c.title} style={{ width: "100%", borderRadius: 12 }} />
              <figcaption className="loading-text" style={{ marginTop: 6 }}>{c.title}</figcaption>
            </figure>
          ))}
        </div>
      )}
    </div>
  );
}

function sourceLabel(info) {
  if (!info?.loaded) return "не вибрано";
  const map = {
    synthetic: "Синтетичний",
    kaggle: "Kaggle",
    custom: "Власний CSV",
    url: "URL",
  };
  return map[info.source] || info.source || "завантажено";
}

function fmt(v) {
  return Math.abs(v) >= 1000 ? v.toFixed(0) : v.toFixed(2);
}

function PageHeader() {
  return (
    <div className="page-header">
      <p className="eyebrow">01 · розвідка даних</p>
      <h1>Exploratory Data Analysis</h1>
      <p>
        Оберіть джерело даних, потім перегляньте пропуски, викиди, кореляції та PCA
        перед тренуванням моделі.
      </p>
    </div>
  );
}
