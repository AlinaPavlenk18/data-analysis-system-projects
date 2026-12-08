import { useState } from "react";
import { Box, Container, FormControl, InputLabel, MenuItem, Paper, Select, Tab, Tabs, Typography } from "@mui/material";
import InsightsRoundedIcon from "@mui/icons-material/InsightsRounded";
import CalendarMonthRoundedIcon from "@mui/icons-material/CalendarMonthRounded";
import ModelTrainingRoundedIcon from "@mui/icons-material/ModelTrainingRounded";
import QueryStatsRoundedIcon from "@mui/icons-material/QueryStatsRounded";
import SettingsSuggestRoundedIcon from "@mui/icons-material/SettingsSuggestRounded";
import StorefrontRoundedIcon from "@mui/icons-material/StorefrontRounded";
import AutoAwesomeRoundedIcon from "@mui/icons-material/AutoAwesomeRounded";
import * as api from "./api.js";
import { useLoad, State } from "./components.jsx";
import DataTab from "./tabs/DataTab.jsx";
import SeasonalityTab from "./tabs/SeasonalityTab.jsx";
import TrainTab from "./tabs/TrainTab.jsx";
import ForecastTab from "./tabs/ForecastTab.jsx";
import SystemTab from "./tabs/SystemTab.jsx";

const TABS = [
  { label: "Огляд даних", icon: <InsightsRoundedIcon /> },
  { label: "Сезонність", icon: <CalendarMonthRoundedIcon /> },
  { label: "Навчання", icon: <ModelTrainingRoundedIcon /> },
  { label: "Прогноз", icon: <QueryStatsRoundedIcon /> },
  { label: "Система", icon: <SettingsSuggestRoundedIcon /> },
];

export default function App() {
  const [tab, setTab] = useState(0);
  const [store, setStore] = useState("");
  const [family, setFamily] = useState("");
  const [version, setVersion] = useState(0); // bump after training to refresh dependent views
  const summary = useLoad(() => api.getSummary(), []);
  const scope = { store_nbr: store === "" ? null : Number(store), family: family || null };
  const sum = summary.data;

  return (
    <Box className="app-shell">
      <div className="bg-orbs" aria-hidden="true"><span /><span /><span /></div>
      <Container maxWidth="xl" className="app-container">
        <Paper elevation={0} className="hero">
          <Box className="hero-heading">
            <Box className="hero-mark"><StorefrontRoundedIcon /></Box>
            <Box>
              <Typography variant="overline" className="hero-kicker">RETAIL INTELLIGENCE · FAVORITA</Typography>
              <Typography variant="h4" component="h1">Прогнозування попиту</Typography>
              <Typography className="hero-subtitle">Аналітика продажів і моделі прогнозування в одному просторі</Typography>
            </Box>
          </Box>
          <Box className="hero-badge"><AutoAwesomeRoundedIcon fontSize="small" /> Prophet + LightGBM</Box>
        </Paper>

        <State s={summary} text="Завантаження датасету (перше читання може тривати до хвилини)…" />
        {sum && (
          <Paper elevation={0} className="scope-bar">
            <Box className="scope-heading">
              <Typography variant="subtitle1" fontWeight={700}>Область аналізу</Typography>
              <Typography variant="body2" color="text.secondary">Оберіть магазин і товарну категорію</Typography>
            </Box>
            <FormControl size="small" className="scope-select">
              <InputLabel id="store-label">Магазин</InputLabel>
              <Select labelId="store-label" label="Магазин" value={store} onChange={(e) => setStore(e.target.value)}>
                <MenuItem value="">Усі магазини</MenuItem>
                {sum.stores.map((s) => <MenuItem key={s.store_nbr} value={s.store_nbr}>#{s.store_nbr} {s.city}</MenuItem>)}
              </Select>
            </FormControl>
            <FormControl size="small" className="scope-select">
              <InputLabel id="family-label">Категорія товарів</InputLabel>
              <Select labelId="family-label" label="Категорія товарів" value={family} onChange={(e) => setFamily(e.target.value)}>
                <MenuItem value="">Усі категорії</MenuItem>
                {sum.families.map((f) => <MenuItem key={f} value={f}>{f}</MenuItem>)}
              </Select>
            </FormControl>
          </Paper>
        )}

        <Paper elevation={0} className="navigation-card">
          <Tabs value={tab} onChange={(_, value) => setTab(value)} variant="scrollable" scrollButtons="auto" allowScrollButtonsMobile>
            {TABS.map(({ label, icon }) => <Tab key={label} icon={icon} iconPosition="start" label={label} />)}
          </Tabs>
        </Paper>
        <Box className="tab-content">
          {tab === 0 && <DataTab scope={scope} summary={sum} />}
          {tab === 1 && <SeasonalityTab scope={scope} />}
          {tab === 2 && <TrainTab scope={scope} onTrained={() => setVersion((v) => v + 1)} />}
          {tab === 3 && <ForecastTab scope={scope} version={version} goTrain={() => setTab(2)} />}
          {tab === 4 && <SystemTab version={version} onChange={() => setVersion((v) => v + 1)} />}
        </Box>
        <Typography className="footer-note">Retail Demand Forecasting <span>•</span> Data-driven decisions</Typography>
      </Container>
    </Box>
  );
}
