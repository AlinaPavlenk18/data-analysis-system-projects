import React from "react";
import { createRoot } from "react-dom/client";
import { createTheme, CssBaseline, ThemeProvider } from "@mui/material";
import App from "./App.jsx";
import "./styles.css";

const theme = createTheme({
	palette: {
		mode: "dark",
		primary: { main: "#38bdf8", dark: "#0284c7", light: "#7dd3fc" },
		secondary: { main: "#818cf8", dark: "#6366f1", light: "#a5b4fc" },
		background: { default: "#03070d", paper: "rgba(10, 20, 36, 0.62)" },
		text: { primary: "#f0f9ff", secondary: "#94a3b8" },
		divider: "rgba(255,255,255,0.08)",
	},
	shape: { borderRadius: 14 },
	typography: {
		fontFamily: 'Inter, "Segoe UI", Roboto, Arial, sans-serif',
		h4: { fontWeight: 800, letterSpacing: "-0.035em" },
		h6: { fontWeight: 700, letterSpacing: "-0.02em" },
		button: { fontWeight: 650, textTransform: "none" },
	},
	components: {
		MuiButton: {
			styleOverrides: {
				root: { borderRadius: 10, paddingInline: 18, transition: "transform .2s, box-shadow .2s" },
				containedPrimary: {
					background: "linear-gradient(120deg, #0284c7, #0ea5e9 55%, #818cf8)",
					color: "#fff",
					boxShadow: "0 8px 24px rgba(14,165,233,.35)",
					"&:hover": { transform: "translateY(-1px)", boxShadow: "0 12px 32px rgba(14,165,233,.5)" },
				},
			},
		},
		MuiPaper: { styleOverrides: { root: { backgroundImage: "none" }, rounded: { borderRadius: 18 } } },
		MuiMenu: { styleOverrides: { paper: { background: "#0b1626 !important", backdropFilter: "blur(12px)" } } },
		MuiTab: { styleOverrides: { root: { minHeight: 58, textTransform: "none", fontWeight: 650 } } },
	},
});

createRoot(document.getElementById("root")).render(
	<ThemeProvider theme={theme}>
		<CssBaseline />
		<App />
	</ThemeProvider>,
);
