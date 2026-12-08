import { useState } from "react";
import { ToggleButton, ToggleButtonGroup } from "@mui/material";
import { ResponsiveContainer, ComposedChart, BarChart, Bar, Line, XAxis, YAxis, Tooltip, Legend, CartesianGrid } from "recharts";
import * as api from "../api.js";
import { Card, Panel, State, useLoad, fmt } from "../components.jsx";

export default function DataTab({ scope, summary }) {
  const [freq, setFreq] = useState("W");
  const series = useLoad(() => api.getSeries(scope, freq), [scope.store_nbr, scope.family, freq]);
  return (
    <>
      {summary && (
        <div className="grid">
          <Card label="Рядків" value={fmt(summary.rows)} />
          <Card label="Період" value={`${summary.date_min} → ${summary.date_max}`} />
          <Card label="Магазинів" value={summary.stores.length} />
          <Card label="Категорій" value={summary.families.length} />
        </div>
      )}
      <Panel title="Динаміка продажів і промо">
        <ToggleButtonGroup className="chart-period" exclusive size="small" value={freq} onChange={(_, value) => value && setFreq(value)} aria-label="Період графіка">
          {[['D', 'Дні'], ['W', 'Тижні'], ['M', 'Місяці']].map(([k, l]) =>
            <ToggleButton key={k} value={k}>{l}</ToggleButton>)}
        </ToggleButtonGroup>
        <State s={series} text="Завантаження ряду…" />
        {series.data && (
          <ResponsiveContainer width="100%" height={320}>
            <ComposedChart data={series.data}>
              <CartesianGrid strokeDasharray="3 3" stroke="#ffffff14" />
              <XAxis dataKey="ds" minTickGap={40} tickLine={false} axisLine={false} />
              <YAxis yAxisId="l" tickFormatter={(v) => fmt(v)} />
              <YAxis yAxisId="r" orientation="right" tickFormatter={(v) => fmt(v)} />
              <Tooltip formatter={(v) => fmt(v)} />
              <Legend />
              <Bar yAxisId="r" dataKey="promo" name="Промо (позицій)" fill="#2dd4bf" opacity={0.52} radius={[5, 5, 0, 0]} />
              <Line yAxisId="l" dataKey="sales" name="Продажі" stroke="#38bdf8" dot={false} strokeWidth={2.5} />
            </ComposedChart>
          </ResponsiveContainer>
        )}
      </Panel>
      {summary && (
        <div className="two">
          <Panel title="Продажі за категоріями">
            <ResponsiveContainer width="100%" height={300}>
              <BarChart data={summary.sales_by_family} layout="vertical" margin={{ left: 60 }}>
                <XAxis type="number" tickFormatter={(v) => fmt(v)} /><YAxis type="category" dataKey="name" width={110} />
                <Tooltip formatter={(v) => fmt(v)} /><Bar dataKey="value" name="Продажі" fill="#818cf8" radius={[0, 5, 5, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </Panel>
          <Panel title="Топ магазинів за продажами">
            <ResponsiveContainer width="100%" height={300}>
              <BarChart data={summary.sales_by_store}>
                <XAxis dataKey="name" /><YAxis tickFormatter={(v) => fmt(v)} />
                <Tooltip formatter={(v) => fmt(v)} /><Bar dataKey="value" name="Продажі" fill="#fbbf24" radius={[5, 5, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </Panel>
        </div>
      )}
    </>
  );
}
