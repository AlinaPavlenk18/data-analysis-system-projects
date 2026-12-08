import { useCallback, useEffect, useState } from "react";
import { Alert, Box, Card as MuiCard, CardContent, CircularProgress, Paper, Stack, Typography } from "@mui/material";

export const fmt = (n, d = 0) =>
  n === null || n === undefined || Number.isNaN(n) ? "—" : Number(n).toLocaleString("uk-UA", { maximumFractionDigits: d });

export function useAsync() {
  const [s, set] = useState({ loading: false, error: null, data: null });
  const run = useCallback(async (fn) => {
    set((p) => ({ ...p, loading: true, error: null }));
    try { const data = await fn(); set({ loading: false, error: null, data }); return data; }
    catch (e) { set({ loading: false, error: e.message, data: null }); return null; }
  }, []);
  return [s, run];
}

export function useLoad(fn, deps) {
  const [s, run] = useAsync();
  useEffect(() => { run(fn); /* eslint-disable-next-line */ }, deps);
  return s;
}

export const Loader = ({ text = "Завантаження…" }) => (
  <Stack className="status-message">
    <CircularProgress size={20} thickness={5} /><Typography color="text.secondary">{text}</Typography>
  </Stack>
);
export const ErrorBox = ({ error }) => (error ? <Alert severity="error" className="status-message">{error}</Alert> : null);
export const Card = ({ label, value, hint }) => (
  <MuiCard elevation={0} className="metric-card"><CardContent>
    <Typography variant="body2" color="text.secondary" fontWeight={600}>{label}</Typography>
    <Typography variant="h5" component="div" className="metric-value">{value}</Typography>
    {hint && <Typography variant="caption" color="text.secondary">{hint}</Typography>}
  </CardContent></MuiCard>
);
export const Panel = ({ title, children }) => (
  <Paper component="section" elevation={0} className="panel">
    <Typography variant="h6" component="h2" className="panel-title">{title}</Typography>
    <Box>{children}</Box>
  </Paper>
);
export const State = ({ s, text }) => (s.loading ? <Loader text={text} /> : <ErrorBox error={s.error} />);
