from __future__ import annotations

import numpy as np
import pandas as pd

from src.f1_podium_prediction.components.data_cleaning import DataCleaner
from src.f1_podium_prediction.configuration import FeatureConfig
from src.f1_podium_prediction.exception import LeakageError
from src.f1_podium_prediction.logger import get_logger


ID_COLUMNS = ["raceId", "driverId", "constructorId", "date"]


def add_form_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add strictly pre-race form features to one row per race and driver."""
    required = {"raceId", "driverId", "constructorId", "year", "round", "date",
                "positionOrder", "points"}
    missing = required.difference(df.columns)
    if missing:
        raise LeakageError(f"Feature frame missing required columns: {sorted(missing)}")

    frame = df.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["positionOrder"] = pd.to_numeric(frame["positionOrder"], errors="coerce")
    frame["points"] = pd.to_numeric(frame["points"], errors="coerce").fillna(0.0)
    frame = frame.sort_values(["date", "raceId"], kind="mergesort").reset_index(drop=True)
    frame["is_podium"] = (frame["positionOrder"] <= 3).astype(int)
    frame["is_win"] = (frame["positionOrder"] == 1).astype(int)

    g = frame.groupby("driverId", sort=False)
    n = g.cumcount()
    def safe(values: pd.Series) -> pd.Series:
        return values / n.replace(0, np.nan)
    frame["drv_starts"] = n
    frame["drv_podium_rate"] = safe(g["is_podium"].cumsum() - frame["is_podium"])
    frame["drv_win_rate"] = safe(g["is_win"].cumsum() - frame["is_win"])
    frame["drv_avg_points"] = safe(g["points"].cumsum() - frame["points"])
    frame["drv_form5_finish"] = g["positionOrder"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).mean()
    )
    frame["drv_form5_podium"] = g["is_podium"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).mean()
    )
    if "circuitId" in frame.columns:
        driver_circuit = frame.groupby(["driverId", "circuitId"], sort=False)
        circuit_starts = driver_circuit.cumcount().replace(0, np.nan)
        frame["drv_circuit_podium_rate"] = (
            driver_circuit["is_podium"].cumsum() - frame["is_podium"]
        ) / circuit_starts
        frame["drv_circuit_avg_finish"] = (
            driver_circuit["positionOrder"].cumsum() - frame["positionOrder"]
        ) / circuit_starts

    cr = (
        frame.groupby(["constructorId", "raceId", "date"], as_index=False)
        .agg(c_pod=("is_podium", "sum"), c_pts=("points", "sum"), c_n=("is_podium", "size"))
        .sort_values(["constructorId", "date", "raceId"], kind="mergesort")
    )
    cg = cr.groupby("constructorId", sort=False)
    prior_n = cg["c_n"].cumsum() - cr["c_n"]
    cr["con_podium_rate"] = (cg["c_pod"].cumsum() - cr["c_pod"]) / prior_n.replace(0, np.nan)
    cr["con_avg_points"] = (cg["c_pts"].cumsum() - cr["c_pts"]) / prior_n.replace(0, np.nan)
    prior_podium = cg["c_pod"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).sum()
    )
    prior_starts = cg["c_n"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).sum()
    )
    cr["con_form5_podium"] = prior_podium / prior_starts.replace(0, np.nan)
    if "circuitId" in frame.columns:
        constructor_circuit = (
            frame.groupby(
                ["constructorId", "circuitId", "raceId", "date"], as_index=False
            )
            .agg(c_pod=("is_podium", "sum"), c_n=("is_podium", "size"))
            .sort_values(["constructorId", "circuitId", "date", "raceId"], kind="mergesort")
        )
        circuit_team_group = constructor_circuit.groupby(
            ["constructorId", "circuitId"], sort=False
        )
        prior_circuit_starts = (
            circuit_team_group["c_n"].cumsum() - constructor_circuit["c_n"]
        )
        constructor_circuit["con_circuit_podium_rate"] = (
            circuit_team_group["c_pod"].cumsum() - constructor_circuit["c_pod"]
        ) / prior_circuit_starts.replace(0, np.nan)
        frame = frame.merge(
            constructor_circuit[
                ["constructorId", "circuitId", "raceId", "con_circuit_podium_rate"]
            ],
            on=["constructorId", "circuitId", "raceId"],
            how="left",
        )
    frame = frame.merge(
        cr[["constructorId", "raceId", "con_podium_rate", "con_avg_points", "con_form5_podium"]],
        on=["constructorId", "raceId"],
        how="left",
    )

    frame = frame.sort_values(["year", "round", "raceId"], kind="mergesort").reset_index(drop=True)
    frame["drv_season_pts_before"] = (
        frame.groupby(["year", "driverId"])["points"].cumsum() - frame["points"]
    )
    cs = (
        frame.groupby(["year", "round", "raceId", "constructorId"], as_index=False)["points"].sum()
        .sort_values(["year", "round"], kind="mergesort")
    )
    cs["con_season_pts_before"] = (
        cs.groupby(["year", "constructorId"])["points"].cumsum() - cs["points"]
    )
    frame = frame.merge(
        cs[["raceId", "constructorId", "con_season_pts_before"]],
        on=["raceId", "constructorId"],
        how="left",
    )

    frame["drv_season_rank"] = frame.groupby(["year", "raceId"])["drv_season_pts_before"].rank(
        method="min", ascending=False
    )
    frame["con_season_rank"] = frame.groupby(["year", "raceId"])["con_season_pts_before"].rank(
        method="min", ascending=False
    )
    frame["grid_rank_in_team"] = frame.groupby(["raceId", "constructorId"])["grid"].rank(
        method="min", ascending=True
    )
    if "qualifying_position" in frame.columns:
        frame["qualifying_rank_in_team"] = frame.groupby(
            ["raceId", "constructorId"]
        )["qualifying_position"].rank(method="min", ascending=True)
        frame["teammate_quali_delta"] = (
            frame["qualifying_position"]
            - frame.groupby(["raceId", "constructorId"])["qualifying_position"].transform("min")
        )
    if "grid" in frame.columns:
        frame["teammate_grid_delta"] = (
            frame["grid"] - frame.groupby(["raceId", "constructorId"])["grid"].transform("min")
        )
    frame = frame.sort_values(["date", "raceId"], kind="mergesort").reset_index(drop=True)
    return frame


class FeatureEngineer:
    def __init__(self, feature_config: FeatureConfig) -> None:
        self.feature_config = feature_config
        self.logger = get_logger(__name__)

    def build_model_frame(self, tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
        tables = DataCleaner().clean_tables(tables)
        races = tables["races"][["raceId", "year", "round", "circuitId", "name", "date"]].rename(
            columns={"name": "race_name"}
        )
        results = tables["results"][
            ["raceId", "driverId", "constructorId", "grid", "positionOrder", "points"]
        ]
        drivers = tables["drivers"][["driverId", "driverRef", "forename", "surname"]]
        constructors = tables["constructors"][["constructorId", "constructorRef", "name"]].rename(
            columns={"name": "constructor_name"}
        )
        circuit_frame = tables["circuits"].copy()
        circuit_frame["name"] = circuit_frame.get("name", circuit_frame.get("circuitRef", "unknown"))
        circuit_frame["lat"] = pd.to_numeric(circuit_frame.get("lat", np.nan), errors="coerce")
        circuit_frame["lng"] = pd.to_numeric(circuit_frame.get("lng", np.nan), errors="coerce")
        circuits = circuit_frame[["circuitId", "name", "country", "lat", "lng"]].rename(
            columns={"name": "circuit_name", "country": "circuit_country"}
        )
        qualifying = (
            tables["qualifying"][["raceId", "driverId", "constructorId", "position"]]
            .rename(columns={"position": "qualifying_position"})
            .sort_values(["raceId", "driverId", "qualifying_position"])
            .drop_duplicates(["raceId", "driverId", "constructorId"], keep="first")
        )

        frame = (
            results.merge(races, on="raceId", how="left")
            .merge(drivers, on="driverId", how="left")
            .merge(constructors, on="constructorId", how="left")
            .merge(circuits, on="circuitId", how="left")
            .merge(qualifying, on=["raceId", "driverId", "constructorId"], how="left")
        )
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
        frame["grid"] = pd.to_numeric(frame["grid"], errors="coerce").replace(0, np.nan)
        frame["qualifying_position"] = pd.to_numeric(
            frame["qualifying_position"], errors="coerce"
        ).fillna(frame["grid"])
        frame["grid_penalty"] = frame["grid"] - frame["qualifying_position"]
        frame["pit_lane_start"] = frame["grid"].isna().astype(int)
        frame["season_progress"] = frame["round"] / frame.groupby("year")["round"].transform("max")
        frame["driver_name"] = (
            frame["forename"].fillna("") + " " + frame["surname"].fillna("")
        ).str.strip()
        frame["circuit_country"] = frame["circuit_country"].fillna("unknown").astype(str)
        frame["constructor_name"] = frame["constructor_name"].fillna("unknown").astype(str)
        frame["positionOrder"] = pd.to_numeric(frame["positionOrder"], errors="coerce")
        frame["points"] = pd.to_numeric(frame["points"], errors="coerce").fillna(0.0)

        frame = add_form_features(frame)
        frame["is_rookie"] = (frame["drv_starts"] == 0).astype(int)
        frame[self.feature_config.target] = (frame["positionOrder"] <= 3).astype(int)

        for column in self.feature_config.numeric_features:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        for column in self.feature_config.categorical_features:
            frame[column] = frame[column].fillna("unknown").astype(str)

        display = [
            "raceId", "driverId", "constructorId", "date", "year", "round", "race_name",
            "circuitId", "circuit_name", "circuit_country", "lat", "lng", "driver_name",
            "constructor_name", "grid", "qualifying_position", "positionOrder", "points",
        ]
        available = [column for column in display if column in frame.columns]
        keep = list(dict.fromkeys(
            ID_COLUMNS + available + [self.feature_config.target] + self.feature_config.model_features
        ))
        missing = [column for column in keep if column not in frame.columns]
        if missing:
            raise LeakageError(f"Missing feature columns: {missing}")
        self.logger.info("Feature frame created with shape %s", frame[keep].shape)
        return frame[keep]
