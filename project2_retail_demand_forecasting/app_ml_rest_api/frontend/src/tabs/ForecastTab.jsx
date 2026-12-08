import { useState } from "react";
import { Alert, Box, Button, Slider, Stack, Typography } from "@mui/material";
import AutoGraphRoundedIcon from "@mui/icons-material/AutoGraphRounded";
import ModelTrainingRoundedIcon from "@mui/icons-material/ModelTrainingRounded";
import { ResponsiveContainer, ComposedChart, Area, Line, XAxis, YAxis, Tooltip, Legend, CartesianGrid } from "recharts";
import * as api from "../api.js";
import { Card, Panel, State, useAsync, fmt } from "../components.jsx";

export default function ForecastTab({ scope, version, goTrain }) {
  const [horizon, setHorizon] = useState(28);
  const [promo, setPromo] = useState(1);
  const [s, run] = useAsync();
  const f = s.data;
  const chart = f && [
    ...f.history.map((h) => ({ ds: h.ds, history: h.y })),
    ...f.forecast.map((p) => ({ ds: p.ds, hybrid: p.hybrid, base: p.base, band: [p.lower, p.upper] })),
  ];
  const needTrain = s.error && s.error.includes("409");
  return (
    <>
      <Panel title="Параметри прогнозу">
          <Stack className="control-row" sx={{ flexDirection: { xs: "column", md: "row" }, alignItems: { xs: "stretch", md: "center" }, gap: 3 }}>
            <Box className="slider-control">
              <Typography variant="body2" fontWeight={600}>Горизонт: {horizon} днів</Typography>
              <Slider min={7} max={90} value={horizon} onChange={(_, value) => setHorizon(value)} aria-label="Горизонт прогнозу" />
            </Box>
            <Box className="slider-control">
              <Typography variant="body2" fontWeight={600}>Інтенсивність промо: ×{promo.toFixed(1)}</Typography>
              <Slider min={0} max={3} step={0.1} value={promo} onChange={(_, value) => setPromo(value)} aria-label="Інтенсивність промо" />
            </Box>
            <Button variant="contained" startIcon={<AutoGraphRoundedIcon />} disabled={s.loading} onClick={() => run(() => api.forecast(scope, horizon, promo))}>Побудувати прогноз</Button>
          </Stack>
        <State s={s} text="Обчислення прогнозу…" />
          {needTrain && <Alert severity="info" action={<Button color="inherit" size="small" startIcon={<ModelTrainingRoundedIcon />} onClick={goTrain}>До навчання</Button>}>Для цієї комбінації ще немає моделі.</Alert>}
        <p className="muted">Сценарій «що, якщо»: множник змінює припущену інтенсивність промо відносно останніх 28 днів. Модель востаннє навчена: {f ? f.trained_at.slice(0, 19).replace("T", " ") : "—"} (версія {version}).</p>
      </Panel>
      {f && (
        <>
          <div className="grid">
            <Card label="Сумарний прогноз" value={fmt(f.total)} hint={`за ${f.forecast.length} дн.`} />
            <Card label="Середньо/день" value={fmt(f.total / f.forecast.length)} />
            <Card label="Припущене промо/день" value={fmt(f.assumptions.promo_level)} />
          </div>
          <Panel title="Історія та прогноз з довірчим інтервалом (~90%)">
            <ResponsiveContainer width="100%" height={360}>
              <ComposedChart data={chart}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="ds" minTickGap={40} />
                <YAxis tickFormatter={(v) => fmt(v)} /><Tooltip formatter={(v) => (Array.isArray(v) ? v.map((x) => fmt(x)).join(" – ") : fmt(v))} /><Legend />
                <Area dataKey="band" name="Інтервал" stroke="none" fill="#0ea5e9" fillOpacity={0.38} />
                <Line dataKey="history" name="Історія" stroke="#94a3b8" dot={false} strokeWidth={2} />
                <Line dataKey="base" name="Базова" stroke="#818cf8" strokeDasharray="5 3" dot={false} />
                <Line dataKey="hybrid" name="Гібрид" stroke="#38bdf8" strokeWidth={2.5} dot={false} /></ComposedChart>
            </ResponsiveContainer>
          </Panel>
          <Panel title="Таблиця прогнозу">
            <div className="scroll"><table><thead><tr><th>Дата</th><th>Прогноз</th><th>Нижня межа</th><th>Верхня межа</th></tr></thead>
              <tbody>{f.forecast.map((p) => <tr key={p.ds}><td>{p.ds}</td><td>{fmt(p.hybrid)}</td><td>{fmt(p.lower)}</td><td>{fmt(p.upper)}</td></tr>)}</tbody></table></div>
          </Panel>
        </>
      )}
    </>
  );
}
