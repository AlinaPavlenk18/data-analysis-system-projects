import { useState } from "react";
import { Box, Button, Slider, Stack, Typography } from "@mui/material";
import ModelTrainingRoundedIcon from "@mui/icons-material/ModelTrainingRounded";
import { ResponsiveContainer, LineChart, Line, BarChart, Bar, XAxis, YAxis, Tooltip, Legend, CartesianGrid } from "recharts";
import * as api from "../api.js";
import { Card, Panel, State, useAsync, fmt } from "../components.jsx";

const NAMES = { naive: "Naive (повтор тижня)", base: "Базова (Prophet / Ridge)", hybrid: "Гібрид (база + бустинг)" };

export default function TrainTab({ scope, onTrained }) {
  const [testDays, setTestDays] = useState(28);
  const [s, run] = useAsync();
  const m = s.data;
  const imp = m && Object.entries(m.feature_importances).map(([name, value]) => ({ name, value })).sort((a, b) => b.value - a.value);
  return (
    <>
      <Panel title="Навчання моделі для вибраного магазину та категорії">
          <Stack className="control-row" sx={{ flexDirection: { xs: "column", sm: "row" }, alignItems: { xs: "stretch", sm: "center" }, gap: 3 }}>
            <Box className="slider-control">
              <Typography variant="body2" fontWeight={600}>Hold-out: {testDays} днів</Typography>
              <Slider min={7} max={90} value={testDays} onChange={(_, value) => setTestDays(value)} aria-label="Hold-out, днів" />
            </Box>
            <Button variant="contained" startIcon={<ModelTrainingRoundedIcon />} disabled={s.loading} onClick={async () => { if (await run(() => api.train(scope, testDays))) onTrained(); }}>
            {s.loading ? "Навчання…" : "Навчити модель"}
            </Button>
          </Stack>
        <State s={s} text="Модель навчається на сервері: оцінка на hold-out + перенавчання на всіх даних…" />
        {m && <p className="muted">Бекенд: {m.base_backend} + {m.corrector_backend} · {m.rows} днів до {m.date_max}</p>}
      </Panel>
      {m && (
        <>
          <Panel title="Порівняння моделей на hold-out">
            <table>
              <thead><tr><th>Модель</th><th>MAE</th><th>RMSE</th><th>MAPE, %</th><th>WAPE, %</th></tr></thead>
              <tbody>{Object.entries(m.metrics).map(([k, v]) => (
                <tr key={k} className={k === "hybrid" ? "hl" : ""}><td>{NAMES[k]}</td><td>{fmt(v.mae)}</td><td>{fmt(v.rmse)}</td><td>{fmt(v.mape, 2)}</td><td>{fmt(v.wape, 2)}</td></tr>
              ))}</tbody>
            </table>
            <div className="grid">
              <Card label="WAPE гібрида" value={`${fmt(m.metrics.hybrid.wape, 2)}%`} />
              <Card label="Δ до naive" value={`${fmt(m.metrics.naive.wape - m.metrics.hybrid.wape, 2)} п.п.`} hint="додатне = краще за naive" />
            </div>
          </Panel>
          <Panel title="Факт vs прогноз на hold-out">
            <ResponsiveContainer width="100%" height={320}>
              <LineChart data={m.holdout}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="ds" />
                <YAxis tickFormatter={(v) => fmt(v)} /><Tooltip formatter={(v) => fmt(v)} /><Legend />
                <Line dataKey="actual" name="Факт" stroke="#94a3b8" strokeWidth={2} dot={false} />
                <Line dataKey="base" name="Базова" stroke="#818cf8" strokeDasharray="5 3" dot={false} />
                <Line dataKey="hybrid" name="Гібрид" stroke="#38bdf8" strokeWidth={2.5} dot={false} /></LineChart>
            </ResponsiveContainer>
          </Panel>
          <Panel title="Важливість ознак корекційної моделі">
            <ResponsiveContainer width="100%" height={300}>
              <BarChart data={imp} layout="vertical" margin={{ left: 30 }}><XAxis type="number" /><YAxis type="category" dataKey="name" width={80} />
                <Tooltip /><Bar dataKey="value" name="Важливість" fill="#fbbf24" radius={[0, 5, 5, 0]} /></BarChart>
            </ResponsiveContainer>
          </Panel>
        </>
      )}
    </>
  );
}
