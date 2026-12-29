from __future__ import annotations

import pandas as pd

from src.f1_podium_prediction.components.feature_engineering import FeatureEngineer
from src.f1_podium_prediction.configuration import FeatureConfig


def feature_config() -> FeatureConfig:
    return FeatureConfig(
        target="is_podium",
        test_start_year=2018,
        numeric_features=[
            "year",
            "round",
            "grid",
            "qualifying_position",
            "grid_penalty",
            "pit_lane_start",
            "season_progress",
            "drv_starts",
            "drv_podium_rate",
            "drv_win_rate",
            "drv_avg_points",
            "drv_form5_finish",
            "drv_form5_podium",
            "drv_circuit_podium_rate",
            "drv_circuit_avg_finish",
            "con_podium_rate",
            "con_avg_points",
            "con_form5_podium",
            "con_circuit_podium_rate",
            "drv_season_pts_before",
            "con_season_pts_before",
            "drv_season_rank",
            "con_season_rank",
            "grid_rank_in_team",
            "qualifying_rank_in_team",
            "teammate_grid_delta",
            "teammate_quali_delta",
            "is_rookie",
        ],
        categorical_features=[
            "constructor_name",
            "circuit_country",
        ],
    )


def test_history_features_do_not_use_current_race_result() -> None:
    tables = {
        "races": pd.DataFrame(
            {
                "raceId": [1, 2],
                "year": [2020, 2020],
                "round": [1, 2],
                "circuitId": [1, 1],
                "name": ["A", "B"],
                "date": ["2020-01-01", "2020-02-01"],
            }
        ),
        "results": pd.DataFrame(
            {
                "raceId": [1, 2],
                "driverId": [10, 10],
                "constructorId": [100, 100],
                "grid": [1, 5],
                "positionOrder": [1, 5],
                "points": [25, 10],
            }
        ),
        "drivers": pd.DataFrame(
            {
                "driverId": [10],
                "driverRef": ["driver"],
                "forename": ["Test"],
                "surname": ["Driver"],
                "nationality": ["British"],
            }
        ),
        "constructors": pd.DataFrame(
            {
                "constructorId": [100],
                "constructorRef": ["team"],
                "name": ["Test Team"],
                "nationality": ["German"],
            }
        ),
        "circuits": pd.DataFrame(
            {
                "circuitId": [1],
                "circuitRef": ["track"],
                "country": ["UK"],
            }
        ),
        "qualifying": pd.DataFrame(
            {
                "raceId": [1, 2],
                "driverId": [10, 10],
                "constructorId": [100, 100],
                "position": [1, 5],
            }
        ),
    }

    frame = FeatureEngineer(feature_config()).build_model_frame(tables)

    assert frame.loc[
        frame["raceId"] == 1,
        "drv_starts",
    ].item() == 0

    assert frame.loc[
        frame["raceId"] == 2,
        "drv_podium_rate",
    ].item() == 1.0