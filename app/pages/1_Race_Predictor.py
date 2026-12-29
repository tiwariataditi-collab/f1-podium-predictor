from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import plotly.express as px
import streamlit as st

from app.loaders import load_history, load_predictor
from app.theme import apply_theme, team_color
from app.ui import footer, page_header


st.set_page_config(page_title="Race Predictor", page_icon="🏁", layout="wide")
apply_theme()
page_header()
st.title("Race Predictor")

store = load_history()
predictor = load_predictor()
historical, what_if = st.tabs(["Replay historical race", "Build a race"])

with historical:
    seasons = store.list_seasons()
    year = st.selectbox("Season", seasons)
    races = store.list_races(year)
    race_label = st.selectbox(
        "Race",
        races["raceId"].tolist(),
        format_func=lambda value: races.loc[races["raceId"] == value, "race_name"].iloc[0],
    )
    entries = store.race_entries(race_label)
    predictions = predictor.predict_frame(entries)
    predictions["team"] = predictions["constructor_name"]
    predictions["color"] = predictions["team"].map(team_color)
    fig = px.bar(
        predictions.sort_values("podium_probability"),
        x="podium_probability", y="driver_name", color="team",
        color_discrete_map={team: team_color(team) for team in predictions["team"].unique()},
        template="plotly_dark",
    )
    fig.update_layout(height=500)
    st.plotly_chart(fig, use_container_width=True)
    show_actual = st.toggle("Reveal actual result")
    if show_actual:
        caught = int((predictions["predicted_is_podium"].fillna(0) * predictions["is_podium"]).sum())
        st.success(f"Model top-3 result: {caught} / 3 actual podium drivers in the shown top set")
        predictions["result"] = predictions["positionOrder"].apply(
            lambda value: "Podium" if value <= 3 else "No podium"
        )
    st.dataframe(predictions[["predicted_rank", "driver_name", "constructor_name",
                              "podium_probability", "grid", "qualifying_position"]],
                 use_container_width=True)

with what_if:
    st.caption("Future what-if results are educational; unknown drivers use rookie defaults.")
    circuits = store.circuits
    circuit_name = st.selectbox("Circuit", circuits["name"].tolist())
    circuit_id = int(circuits.loc[circuits["name"] == circuit_name, "circuitId"].iloc[0])
    year = st.number_input("Year", min_value=2025, max_value=2035, value=2025)
    round_number = st.number_input("Round", min_value=1, max_value=30, value=1)
    latest = store.history.sort_values("date").drop_duplicates("raceId", keep="last")
    team_options = store.constructors["name"].tolist()
    driver_options = store.drivers["full_name"].tolist()
    default_rows = store.history.sort_values("date").tail(20)
    rows = []
    for i, row in default_rows.drop_duplicates("driverId").head(20).iterrows():
        rows.append({
            "driver": row["driver_name"],
            "team": row["constructor_name"],
            "grid": int(row["grid"]) if pd.notna(row["grid"]) else 20,
            "qualifying_position": int(row["qualifying_position"]) if pd.notna(row["qualifying_position"]) else 20,
        })
    edited = st.data_editor(pd.DataFrame(rows), num_rows="dynamic", use_container_width=True)
    grid_slots = edited["grid"].tolist()
    if len(set(grid_slots)) != len(grid_slots):
        st.error("Duplicate grid slots are not allowed")
    else:
        if st.button("Predict race", type="primary"):
            entries = []
            for _, row in edited.iterrows():
                driver_id = store.drivers.loc[
                    store.drivers["full_name"] == row["driver"], "driverId"
                ]
                constructor_id = store.constructors.loc[
                    store.constructors["name"] == row["team"], "constructorId"
                ]
                entries.append({
                    "driverId": int(driver_id.iloc[0]) if not driver_id.empty else -1,
                    "constructorId": int(constructor_id.iloc[0]) if not constructor_id.empty else -1,
                    "grid": row["grid"],
                    "qualifying_position": row["qualifying_position"],
                })
            race = {"raceId": -1, "year": int(year), "round": int(round_number),
                    "circuitId": circuit_id, "date": f"{int(year)}-12-31"}
            try:
                result = predictor.predict_race(entries, race)
                driver_names = store.drivers.set_index("driverId")["full_name"]
                constructor_names = store.constructors.set_index("constructorId")["name"]
                result["driver_name"] = (
                    result["driverId"].map(driver_names).fillna("Unknown driver")
                )
                result["constructor_name"] = (
                    result["constructorId"].map(constructor_names).fillna("Unknown team")
                )
                st.dataframe(result[["predicted_rank", "driver_name", "constructor_name",
                                      "podium_probability", "normalised_probability"]],
                             use_container_width=True)
                st.toast("Race prediction complete")
            except Exception as exc:
                st.error(f"Could not predict race: {exc}")
footer()
