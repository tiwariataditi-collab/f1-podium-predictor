from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import plotly.express as px
import streamlit as st

from app.loaders import load_metrics
from app.theme import apply_theme
from app.ui import footer, page_header

st.set_page_config(page_title="Model Lab", page_icon="📊", layout="wide")
apply_theme()
page_header()
st.title("Model Lab")

comparison_path = Path("reports/model_comparison.csv")
if comparison_path.exists():
    comparison = pd.read_csv(comparison_path)
    st.subheader("Candidate comparison")
    st.dataframe(comparison, use_container_width=True)

backtest_path = Path("reports/backtest_by_season.csv")
if backtest_path.exists():
    backtest = pd.read_csv(backtest_path)
    st.subheader("Walk-forward by season")
    st.caption(
        "Each season is scored by models trained only on earlier seasons. "
        "Candidate settings are fixed for this diagnostic; the grid baseline is shown for context."
    )
    available_models = sorted(
        model for model in backtest["model"].dropna().unique()
        if model != "grid_baseline"
    )
    if available_models:
        selected_model = st.selectbox("Model", available_models)
        model_rows = backtest[backtest["model"] == selected_model]
        grid_rows = backtest[backtest["model"] == "grid_baseline"]
        fig = px.line(
            model_rows, x="year", y="winner_acc_pct", markers=True,
            template="plotly_dark", labels={"winner_acc_pct": "Winner accuracy (%)"},
        )
        fig.add_scatter(
            x=grid_rows["year"], y=grid_rows["winner_acc_pct"],
            mode="lines+markers", name="Grid baseline",
        )
    else:
        st.info("Backtest report has no candidate model rows yet.")
        fig = None
    if fig is not None:
        fig.update_layout(yaxis_title="Winner accuracy (%)")
        st.plotly_chart(fig, use_container_width=True)

metrics = load_metrics()
st.subheader("Hold-out summary")
st.info(
    "ROC-AUC and Average Precision measure how well drivers are ranked; "
    "they are not race-win percentages. Always compare race-level results with the grid baseline."
)
st.json(metrics)
footer()
