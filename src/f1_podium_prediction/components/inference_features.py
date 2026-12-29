from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.f1_podium_prediction.components.feature_engineering import add_form_features
from src.f1_podium_prediction.exception import InferenceError


class HistoryStore:
    def __init__(self, app_dir: str | Path = "data/app") -> None:
        self.app_dir = Path(app_dir)
        self.history = pd.read_csv(self.app_dir / "history.csv")
        self.drivers = pd.read_csv(self.app_dir / "drivers.csv")
        self.constructors = pd.read_csv(self.app_dir / "constructors.csv")
        self.circuits = pd.read_csv(self.app_dir / "circuits.csv")

    def list_seasons(self) -> list[int]:
        return sorted(self.history["year"].dropna().astype(int).unique(), reverse=True)

    def list_races(self, year: int) -> pd.DataFrame:
        return (
            self.history.drop_duplicates("raceId")
            .loc[lambda frame: frame["year"] == year, ["raceId", "race_name", "round", "date"]]
            .sort_values("round")
        )

    def race_entries(self, race_id: int) -> pd.DataFrame:
        return self.history.loc[self.history["raceId"] == race_id].copy()


class InferenceFeatureBuilder:
    def __init__(self, history_store: HistoryStore) -> None:
        self.store = history_store

    def build(self, entries: list[dict], race: dict) -> pd.DataFrame:
        if not entries:
            raise InferenceError("At least one driver entry is required")
        required = {"driverId", "constructorId", "grid", "qualifying_position"}
        for entry in entries:
            missing = required.difference(entry)
            if missing:
                raise InferenceError(f"Entry is missing columns: {sorted(missing)}")

        grids = [float(entry["grid"]) for entry in entries]
        if len(grids) != len(set(grids)):
            raise InferenceError("Duplicate grid slots are not allowed")

        pending = pd.DataFrame(entries)
        pending["raceId"] = int(race.get("raceId", -1))
        pending["year"] = int(race["year"])
        pending["round"] = int(race["round"])
        pending["date"] = pd.Timestamp(race["date"])
        pending["positionOrder"] = np.nan
        pending["points"] = 0.0
        pending["qualifying_position"] = pd.to_numeric(
            pending["qualifying_position"], errors="coerce"
        ).fillna(pending["grid"])
        pending["grid"] = pd.to_numeric(pending["grid"], errors="coerce").replace(0, np.nan)
        pending["grid_penalty"] = pending["grid"] - pending["qualifying_position"]
        pending["pit_lane_start"] = pending["grid"].isna().astype(int)

        circuit_id = int(race.get("circuitId", 0))
        circuit = self.store.circuits.loc[
            self.store.circuits["circuitId"] == circuit_id
        ]
        pending["circuitId"] = circuit_id
        pending["circuit_country"] = (
            str(circuit.iloc[0]["country"]) if not circuit.empty else "unknown"
        )
        pending["constructor_name"] = pending["constructorId"].map(
            self.store.constructors.set_index("constructorId")["name"]
        ).fillna("unknown")
        pending["driver_name"] = pending["driverId"].map(
            self.store.drivers.set_index("driverId").get(
                "full_name", pd.Series(dtype="object")
            )
        ).fillna("Unknown driver")

        history = self.store.history.copy()
        keep = [
            "raceId", "driverId", "constructorId", "circuitId", "year", "round", "date",
            "grid", "qualifying_position", "positionOrder", "points",
            "circuit_country", "constructor_name", "driver_name",
        ]
        combined = pd.concat([
            history[[column for column in keep if column in history.columns]],
            pending[[column for column in keep if column in pending.columns]],
        ], ignore_index=True)
        combined = combined.drop_duplicates(["raceId", "driverId"], keep="last")
        combined = add_form_features(combined)
        combined["grid"] = pd.to_numeric(combined["grid"], errors="coerce").replace(0, np.nan)
        combined["qualifying_position"] = pd.to_numeric(
            combined["qualifying_position"], errors="coerce"
        ).fillna(combined["grid"])
        combined["grid_penalty"] = combined["grid"] - combined["qualifying_position"]
        combined["pit_lane_start"] = combined["grid"].isna().astype(int)
        combined["season_progress"] = (
            combined["round"] / combined.groupby("year")["round"].transform("max")
        )
        combined["is_rookie"] = (combined["drv_starts"] == 0).astype(int)
        return combined.loc[combined["raceId"] == pending["raceId"].iloc[0]].copy()
