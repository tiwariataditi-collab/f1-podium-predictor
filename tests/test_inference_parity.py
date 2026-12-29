from pathlib import Path

from src.f1_podium_prediction.components.inference_features import HistoryStore, InferenceFeatureBuilder


def test_historical_race_rows_exist_and_are_probability_safe() -> None:
    app_dir = Path("data/app")
    if not (app_dir / "history.csv").exists():
        return
    store = HistoryStore(app_dir)
    races = store.list_races(2024)
    if races.empty:
        return
    race_row = races.iloc[0]
    entries = []
    frame = store.race_entries(int(race_row["raceId"]))
    for _, row in frame.iterrows():
        entries.append({
            "driverId": int(row["driverId"]),
            "constructorId": int(row["constructorId"]),
            "grid": row["grid"],
            "qualifying_position": row["qualifying_position"],
        })
    race = {
        "raceId": int(race_row["raceId"]),
        "year": 2024,
        "round": int(race_row["round"]),
        "circuitId": int(frame["circuitId"].iloc[0]),
        "date": str(race_row["date"]),
    }
    pending = InferenceFeatureBuilder(store).build(entries, race)
    assert len(pending) == len(entries)
    assert "driver_name" in pending.columns
    assert pending["driver_name"].notna().all()
