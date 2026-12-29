import pandas as pd

from src.f1_podium_prediction.components.backtest import race_level_metrics


def test_oracle_race_metrics() -> None:
    frame = pd.DataFrame({
        "raceId": [1, 1, 1, 1],
        "positionOrder": [1, 2, 3, 4],
        "score": [4, 3, 2, 1],
    })
    assert race_level_metrics(frame, "score") == {
        "top3_hits_of_3": 3.0,
        "exact_podium_pct": 100.0,
        "winner_acc_pct": 100.0,
    }
