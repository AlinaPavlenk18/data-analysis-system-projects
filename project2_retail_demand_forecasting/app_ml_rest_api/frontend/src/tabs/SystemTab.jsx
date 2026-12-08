import { Button } from "@mui/material";
import CheckCircleRoundedIcon from "@mui/icons-material/CheckCircleRounded";
import ErrorOutlineRoundedIcon from "@mui/icons-material/ErrorOutlineRounded";
import * as api from "../api.js";
import { Card, Panel, State, useAsync, useLoad, fmt } from "../components.jsx";

export default function SystemTab({ version, onChange }) {
  const health = useLoad(() => api.getHealth(), [version]);
  const info = useLoad(() => api.getModelInfo(), [version]);
  const [rt, runRetrain] = useAsync();
  const h = health.data, i = info.data;
  return (
    <>
      <State s={health} /><State s={info} />
      {h && i && (
        <div className="grid">
          <Card label="API" value={<span className={`status-indicator ${h.status === "ok" ? "status-ok" : "status-bad"}`}>{h.status === "ok" ? <CheckCircleRoundedIcon /> : <ErrorOutlineRoundedIcon />}{h.status === "ok" ? "Працює" : "Недоступний"}</span>} />
          <Card label="Датасет" value={<span className={`status-indicator ${h.data_available ? "status-ok" : "status-bad"}`}>{h.data_available ? <CheckCircleRoundedIcon /> : <ErrorOutlineRoundedIcon />}{h.data_available ? "Знайдено" : "Немає"}</span>} />
          <Card label="Навчених моделей" value={h.models_trained} />
          <Card label="Базова модель" value={i.base_backend} hint={i.base_backend === "calendar_ridge" ? "Prophet не встановлено" : ""} />
          <Card label="Корекція" value={i.corrector_backend} hint={i.corrector_backend === "gradient_boosting" ? "LightGBM не встановлено" : ""} />
          <Card label="Автооновлення" value={i.auto_retrain_hours > 0 ? `кожні ${i.auto_retrain_hours} год` : "вимкнено"} hint="змінна AUTO_RETRAIN_HOURS" />
        </div>
      )}
      <Panel title="Автоматичне оновлення прогнозів">
        <Button variant="contained" disabled={rt.loading || !h?.models_trained} onClick={async () => { if (await runRetrain(() => api.retrainAll())) onChange(); }}>
          {rt.loading ? "Оновлення…" : "Перенавчити всі моделі зараз"}
        </Button>
        <State s={rt} text="Перенавчання всіх збережених моделей на актуальних даних…" />
        {rt.data && <p className="muted">Готово: {rt.data.filter((x) => x.ok).length}/{rt.data.length} успішно.</p>}
      </Panel>
      {i && (
        <>
          <Panel title="Навчені моделі">
            {i.models.length === 0 ? <p className="muted">Ще немає навчених моделей.</p> : (
              <table><thead><tr><th>Магазин</th><th>Категорія</th><th>Навчено</th><th>Дані до</th><th>WAPE, %</th></tr></thead>
                <tbody>{i.models.map((m) => <tr key={m.key}><td>{m.store_nbr ?? "усі"}</td><td>{m.family ?? "усі"}</td>
                  <td>{m.trained_at.slice(0, 19).replace("T", " ")}</td><td>{m.date_max}</td><td>{fmt(m.metrics.hybrid.wape, 2)}</td></tr>)}</tbody></table>
            )}
          </Panel>
          <Panel title="Історія перенавчань">
            <div className="scroll"><table><thead><tr><th>Час</th><th>Модель</th><th>Тригер</th><th>WAPE, %</th></tr></thead>
              <tbody>{i.history.map((r, k) => <tr key={k}><td>{r.trained_at.slice(0, 19).replace("T", " ")}</td><td>{r.key}</td><td>{r.trigger}</td><td>{fmt(r.wape, 2)}</td></tr>)}</tbody></table></div>
          </Panel>
        </>
      )}
    </>
  );
}
