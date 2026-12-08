import React from "react";
import createPlotlyComponent from "react-plotly.js/factory";
import Plotly from "plotly.js-dist-min";

const PlotlyComponent = createPlotlyComponent(Plotly);

const BASE_LAYOUT = {
  font: { family: "Figtree, sans-serif", color: "#c3cbe6", size: 12 },
  paper_bgcolor: "rgba(0,0,0,0)",
  plot_bgcolor: "rgba(0,0,0,0)",
  margin: { l: 56, r: 24, t: 30, b: 46 },
  colorway: ["#8b5cf6", "#22d3ee", "#f472b6", "#34d399", "#fbbf24"],
  xaxis: { gridcolor: "rgba(255,255,255,0.06)", zerolinecolor: "rgba(255,255,255,0.15)", linecolor: "rgba(255,255,255,0.12)" },
  yaxis: { gridcolor: "rgba(255,255,255,0.06)", zerolinecolor: "rgba(255,255,255,0.15)", linecolor: "rgba(255,255,255,0.12)" },
  legend: { bgcolor: "rgba(0,0,0,0)", font: { color: "#c3cbe6" } },
  hoverlabel: { bgcolor: "#12152b", bordercolor: "#8b5cf6", font: { color: "#e6ecff" } },
};

export default function Plot({ layout = {}, style, ...props }) {
  return (
    <PlotlyComponent
      {...props}
      layout={{
        ...BASE_LAYOUT,
        ...layout,
        xaxis: { ...BASE_LAYOUT.xaxis, ...layout.xaxis },
        yaxis: { ...BASE_LAYOUT.yaxis, ...layout.yaxis },
      }}
      style={{ width: "100%", height: 360, ...style }}
      config={{ displaylogo: false, responsive: true }}
      useResizeHandler
    />
  );
}
