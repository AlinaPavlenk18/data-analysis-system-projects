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

const enc = encodeURIComponent;

export const api = {
  generateData: (n_users, n_items, seed = 42) => post("/data/generate", { n_users, n_items, seed }),
  presets: () => get("/data/presets"),
  loadPreset: (preset) => post("/data/load-preset", { preset }),
  upload: async (interactionsFile, itemsFile) => {
    const form = new FormData();
    form.append("interactions", interactionsFile);
    if (itemsFile) form.append("items", itemsFile);
    const res = await fetch(`${BASE}/data/upload`, { method: "POST", body: form });
    return handle(res);
  },
  dataSource: () => get("/data/source"),

  edaOverview: () => get("/eda/overview"),
  edaRatings: () => get("/eda/ratings"),
  edaLongTail: () => get("/eda/long-tail"),
  edaActivity: () => get("/eda/activity"),
  edaGenres: () => get("/eda/genres"),
  edaTimeline: () => get("/eda/timeline"),
  edaTopItems: (n = 15) => get(`/eda/top-items?n=${n}`),

  train: (payload) => post("/train", payload),
  modelStatus: () => get("/model/status"),
  modelReport: () => get("/model/report"),

  users: (limit = 200) => get(`/users?limit=${limit}`),
  userHistory: (id, n = 30) => get(`/users/${enc(id)}/history?n=${n}`),
  searchItems: (q, limit = 20) => get(`/items/search?q=${enc(q)}&limit=${limit}`),

  compare: (userId, k = 10) => get(`/recommend/${enc(userId)}/compare?k=${k}`),
  coldStart: (payload) => post("/recommend/cold-start", payload),
  similar: (itemId, k = 10) => get(`/items/${enc(itemId)}/similar?k=${k}`),

  embeddingMap: (n = 1500) => get(`/analytics/embedding-map?max_points=${n}`),
};
