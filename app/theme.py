from __future__ import annotations

import plotly.io as pio
import streamlit as st


TEAM_COLORS = {
    "Mercedes": "#00D2BE", "Ferrari": "#DC0000", "Red Bull": "#3671C6",
    "McLaren": "#FF8000", "Aston Martin": "#229971", "Alpine": "#FF87BC",
    "Williams": "#64C4FF", "RB": "#6692FF", "AlphaTauri": "#6692FF",
    "Toro Rosso": "#6692FF", "Haas": "#B6BABD", "Sauber": "#52E252",
    "Alfa Romeo": "#52E252",
}


def team_color(name: str) -> str:
    for team, color in TEAM_COLORS.items():
        if team.lower() in str(name).lower():
            return color
    return "#8C8C8C"


F1_TEMPLATE = dict(
    layout=dict(
        paper_bgcolor="#0B0B0F", plot_bgcolor="#16161D",
        font=dict(color="#F5F5F5"), colorway=["#E10600", "#3671C6", "#00D2BE"],
    )
)
pio.templates["f1_dark"] = pio.templates["plotly_dark"].update(F1_TEMPLATE)


def apply_theme() -> None:
    st.markdown(
        """
        <style>
        .block-container {padding-top: 2rem;}
        [data-testid="stAppViewContainer"] {border-top: 4px solid #E10600;}
        [data-testid="stMetric"], .metric-card {
            background: #16161D; border: 1px solid #2A2A34;
            border-radius: 14px; padding: 1rem;
        }
        body, div, span, p {font-variant-numeric: tabular-nums;}
        </style>
        """,
        unsafe_allow_html=True,
    )
