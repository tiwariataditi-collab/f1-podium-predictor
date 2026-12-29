from __future__ import annotations

import pandas as pd

from src.f1_podium_prediction.exception import DataValidationError
from src.f1_podium_prediction.logger import get_logger


class DataCleaner:
    """Normalise Kaggle null markers and historical shared-driver records."""

    def __init__(self) -> None:
        self.logger = get_logger(__name__)

    def clean_tables(self, tables: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
        cleaned = {name: frame.replace(r"^\\N$", pd.NA, regex=True).copy()
                   for name, frame in tables.items()}

        numeric_rules = {
            "races": ["raceId", "year", "round", "circuitId"],
            "results": ["raceId", "driverId", "constructorId", "grid", "positionOrder", "points"],
            "drivers": ["driverId"],
            "constructors": ["constructorId"],
            "qualifying": ["raceId", "driverId", "constructorId", "position"],
            "circuits": ["circuitId", "lat", "lng"],
        }
        for name, columns in numeric_rules.items():
            if name not in cleaned:
                continue
            for column in columns:
                if column in cleaned[name].columns:
                    cleaned[name][column] = pd.to_numeric(cleaned[name][column], errors="coerce")

        cleaned["results"] = self.collapse_shared_drives(cleaned["results"])
        return cleaned

    def collapse_shared_drives(self, results: pd.DataFrame) -> pd.DataFrame:
        required = {"raceId", "driverId", "positionOrder", "points"}
        missing = required.difference(results.columns)
        if missing:
            raise DataValidationError(f"Results missing shared-drive columns: {sorted(missing)}")

        frame = results.copy()
        agg = {"points": "sum"}
        for column in frame.columns:
            if column not in {"raceId", "driverId", "positionOrder", "points"}:
                agg[column] = "first"

        frame = (
            frame.sort_values(["raceId", "driverId", "positionOrder"], na_position="last")
            .groupby(["raceId", "driverId"], as_index=False)
            .agg({**agg, "positionOrder": "min"})
        )
        if frame.duplicated(["raceId", "driverId"]).any():
            raise DataValidationError("Shared-drive collapse left duplicate race-driver rows")
        self.logger.info("Collapsed shared-driver records; %d unique race-driver rows", len(frame))
        return frame
