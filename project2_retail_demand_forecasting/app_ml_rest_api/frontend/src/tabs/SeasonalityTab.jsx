import { ResponsiveContainer, BarChart, Bar, LineChart, Line, XAxis, YAxis, Tooltip, CartesianGrid } from "recharts";
import * as api from "../api.js";
import { Panel, State, useLoad, fmt } from "../components.jsx";

const Bars = ({ data, color }) => (
  <ResponsiveContainer width="100%" height={240}>
    <BarChart data={data}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="name" />
      <YAxis tickFormatter={(v) => fmt(v)} /><Tooltip formatter={(v) => fmt(v)} />
      <Bar dataKey="value" name="Середні продажі/день" fill={color} /></BarChart>
  </ResponsiveContainer>
);

export default function SeasonalityTab({ scope }) {
  const s = useLoad(() => api.getSeasonality(scope), [scope.store_nbr, scope.family]);
  const d = s.data;
  return (
    <>
      <State s={s} text="Розрахунок сезонності…" />
      {d && (
        <>
          <div className="two">
            <Panel title="Тижнева сезонність"><Bars data={d.weekday} color="#38bdf8" /></Panel>
            <Panel title="Річна сезонність (за місяцями)"><Bars data={d.month} color="#818cf8" /></Panel>
          </div>
          <Panel title="Тренд (середні продажі/день по місяцях)">
            <ResponsiveContainer width="100%" height={260}>
              <LineChart data={d.trend}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="ds" />
                <YAxis tickFormatter={(v) => fmt(v)} /><Tooltip formatter={(v) => fmt(v)} />
                <Line dataKey="value" name="Середні продажі" stroke="#f97316" strokeWidth={2} /></LineChart>
            </ResponsiveContainer>
          </Panel>
          <div className="two">
            <Panel title="Вплив промо"><Bars data={d.promo_effect} color="#fbbf24" /></Panel>
            <Panel title="Вплив свят"><Bars data={d.holiday_effect} color="#ef4444" /></Panel>
          </div>
        </>
      )}
    </>
  );
}
