const BASE = import.meta.env.VITE_API_URL || "/api";

async function handle(res) {
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = body.detail || JSON.stringify(body);
    } catch (_) {}
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return res.json();
}

function get(path) {
  return fetch(`${BASE}${path}`).then(handle);
}

function post(path, body) {
  return fetch(`${BASE}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body ?? {}),
  }).then(handle);
}

export const api = {
  generateData: (n, seed) => post("/data/generate", { n, seed }),
  kagglePresets: () => get("/data/kaggle-presets"),
  loadKaggle: (payload = {}) => post("/data/load-kaggle", payload),
  loadUrl: (url) => post("/data/load-url", { url }),
  uploadDataset: async (file) => {
    const form = new FormData();
    form.append("file", file);
    const res = await fetch(`${BASE}/data/upload`, { method: "POST", body: form });
    return handle(res);
  },
  dataSource: () => get("/data/source"),
  columns: () => get("/data/columns"),
  sample: (n = 20) => get(`/data/sample?n=${n}`),
  categories: (col) => get(`/data/categories/${encodeURIComponent(col)}`),

  edaOverview: () => get("/eda/overview"),
  edaMissing: () => get("/eda/missing"),
  edaSummary: () => get("/eda/summary"),
  edaOutliers: (mult = 1.5) => get(`/eda/outliers?iqr_multiplier=${mult}`),
  edaOutlierTreatment: (column, mult = 1.5) =>
    get(`/eda/outliers/treatment?column=${encodeURIComponent(column)}&iqr_multiplier=${mult}`),
  edaReport: () => get("/eda/report"),
  edaCorrelation: () => get("/eda/correlation"),
  edaPca: (nc = 5) => get(`/eda/pca?n_components=${nc}`),

  train: (payload) => post("/train", payload),
  modelStatus: () => get("/model/status"),

  predictSingle: (values) => post("/predict/single", { values }),
  predictBatch: async (file) => {
    const form = new FormData();
    form.append("file", file);
    const res = await fetch(`${BASE}/predict/batch`, { method: "POST", body: form });
    return handle(res);
  },
  batchExportUrl: () => `${BASE}/predict/batch/export`,

  actualVsPredicted: () => get("/analytics/actual-vs-predicted"),
  sensitivityNumeric: (payload) => post("/analytics/sensitivity/numeric", payload),
  sensitivityCategorical: (payload) => post("/analytics/sensitivity/categorical", payload),
  aggregation: (payload) => post("/analytics/aggregation", payload),
  aggregationExportUrl: (groupBy, useFull) =>
    `${BASE}/analytics/aggregation/export?group_by=${encodeURIComponent(groupBy)}&use_full_dataset=${useFull}`,
};
