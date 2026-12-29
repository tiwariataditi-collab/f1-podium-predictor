from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.f1_podium_prediction.components.data_ingestion import DataIngestion
from src.f1_podium_prediction.components.feature_engineering import FeatureEngineer
from src.f1_podium_prediction.configuration import load_config
from src.f1_podium_prediction.utils import load_object


def build_app_artifacts(config_path: str = "configs/config.yml") -> Path:
    config = load_config(config_path)
    tables = DataIngestion(config.data).load_raw_tables()
    history = FeatureEngineer(config.features).build_model_frame(tables)
    app_dir = Path("data/app")
    app_dir.mkdir(parents=True, exist_ok=True)
    history.to_csv(app_dir / "history.csv", index=False)

    drivers = pd.DataFrame({
        "driverId": history["driverId"].drop_duplicates(),
    }).merge(
        history[["driverId", "driver_name"]].drop_duplicates("driverId"),
        on="driverId", how="left",
    ).rename(columns={"driver_name": "full_name"})
    drivers.to_csv(app_dir / "drivers.csv", index=False)

    history[["constructorId", "constructor_name"]].drop_duplicates("constructorId").rename(
        columns={"constructor_name": "name"}
    ).to_csv(app_dir / "constructors.csv", index=False)

    circuits = (
        history[["circuitId", "circuit_name", "circuit_country", "lat", "lng"]]
        .drop_duplicates("circuitId")
        .rename(columns={"circuit_name": "name", "circuit_country": "country"})
    )
    circuits.to_csv(app_dir / "circuits.csv", index=False)

    model_artifact = load_object(config.artifacts.model_path)
    data_through = pd.to_datetime(history["date"], errors="coerce").max()
    meta = {
        "data_through": data_through.date().isoformat(),
        "n_races": int(history["raceId"].nunique()),
        "trained_through_year": int(model_artifact["trained_through_year"]),
        "best_model_name": model_artifact["best_model_name"],
    }
    (app_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return app_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build compact Streamlit app artifacts")
    parser.add_argument("--config", default="configs/config.yml")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_app_artifacts(args.config)
