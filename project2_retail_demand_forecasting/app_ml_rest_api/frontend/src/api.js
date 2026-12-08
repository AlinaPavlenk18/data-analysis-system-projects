const BASE = (import.meta.env.VITE_API_URL || "http://localhost:8000").replace(/\/$/, "");
const TIMEOUT_MS = 120000;

export class ApiError extends Error {}

function describe(detail) {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) return detail.map((d) => `${(d.loc || []).slice(1).join(".")}: ${d.msg}`).join("; ");
  return "Невідома помилка сервера";
}

async function request(path, options = {}) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), TIMEOUT_MS);
  try {
    const res = await fetch(`${BASE}${path}`, { ...options, headers: { "Content-Type": "application/json" }, signal: ctrl.signal });
    const body = await res.json().catch(() => ({}));
    if (!res.ok) throw new ApiError(`${describe(body.detail)} (HTTP ${res.status})`);
    return body;
  } catch (e) {
    if (e instanceof ApiError) throw e;
    if (e.name === "AbortError") throw new ApiError("Час очікування відповіді API вичерпано");
    throw new ApiError(`API недоступне за адресою ${BASE}. Переконайтесь, що сервіс запущено.`);
  } finally {
    clearTimeout(timer);
  }
}

const qs = (o) => {
  const p = new URLSearchParams();
  Object.entries(o).forEach(([k, v]) => v !== null && v !== undefined && v !== "" && p.append(k, v));
  const s = p.toString();
  return s ? `?${s}` : "";
};
const post = (path, data) => request(path, { method: "POST", body: JSON.stringify(data ?? {}) });

export const getHealth = () => request("/health");
export const getSummary = () => request("/data/summary");
export const getSeries = (scope, freq) => request(`/data/series${qs({ ...scope, freq })}`);
export const getSeasonality = (scope) => request(`/data/seasonality${qs(scope)}`);
export const getModelInfo = () => request("/model/info");
export const train = (scope, test_days) => post("/train", { ...scope, test_days });
export const forecast = (scope, horizon, promo_multiplier) => post("/forecast", { ...scope, horizon, promo_multiplier });
export const retrainAll = () => post("/retrain");
