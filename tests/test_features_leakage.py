from __future__ import annotations

import numpy as np
import pandas as pd

from src.f1_podium_prediction.components.feature_engineering import add_form_features


FEATURE_COLS = [
    "drv_starts", "drv_podium_rate", "drv_win_rate", "drv_avg_points",
    "drv_form5_finish", "drv_form5_podium", "con_podium_rate",
    "con_avg_points", "con_form5_podium", "drv_season_pts_before",
    "con_season_pts_before", "drv_circuit_podium_rate",
    "drv_circuit_avg_finish", "con_circuit_podium_rate",
    "grid_rank_in_team", "qualifying_rank_in_team",
    "teammate_grid_delta", "teammate_quali_delta",
]


def _base_frame() -> pd.DataFrame:
    rows = []
    for race_id, year, round_number, date in [
        (1, 2020, 1, "2020-01-01"), (2, 2020, 2, "2020-02-01"),
        (3, 2021, 1, "2021-01-01"), (4, 2021, 2, "2021-02-01"),
    ]:
        for driver_id in (10, 11):
            rows.append({
                "raceId": race_id, "driverId": driver_id,
                "constructorId": 100 if driver_id == 10 else 101,
                "circuitId": 1 if round_number == 1 else 2,
                "year": year, "round": round_number, "date": date,
                "positionOrder": 1 if race_id == 1 and driver_id == 10 else 2,
                "points": 25.0 if race_id == 1 and driver_id == 10 else 18.0,
                "grid": float(driver_id - 9),
                "qualifying_position": float(driver_id - 9),
            })
    return pd.DataFrame(rows)


def test_features_do_not_see_own_race() -> None:
    base = _base_frame()
    for race_id in (1, 2, 3, 4):
        a = add_form_features(base)
        changed = base.copy()
        mask = changed["raceId"] == race_id
        changed.loc[mask, "positionOrder"] = np.random.default_rng(race_id).permutation(
            changed.loc[mask, "positionOrder"].to_numpy()
        )
        changed.loc[mask, "points"] = np.random.default_rng(race_id + 10).permutation(
            changed.loc[mask, "points"].to_numpy()
        )
        b = add_form_features(changed)
        fa = a[a["raceId"] == race_id].set_index(["driverId", "constructorId"])[FEATURE_COLS].sort_index()
        fb = b[b["raceId"] == race_id].set_index(["driverId", "constructorId"])[FEATURE_COLS].sort_index()
        assert np.allclose(fa.fillna(-1).to_numpy(), fb.fillna(-1).to_numpy(), equal_nan=True)
