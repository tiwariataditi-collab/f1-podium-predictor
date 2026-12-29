import numpy as np

from src.f1_podium_prediction.components.backtest import SeasonWalkForwardSplit


def test_splitter_never_trains_on_future_seasons() -> None:
    groups = np.array([2016] * 2 + [2017] * 2 + [2018] * 2)
    splits = list(SeasonWalkForwardSplit([2017, 2018]).split(None, groups=groups))
    train_2017, validation_2017 = splits[0]
    train_2018, validation_2018 = splits[1]
    assert set(train_2017).issubset({0, 1})
    assert set(validation_2017).issubset({2, 3})
    assert set(train_2018).issubset({0, 1, 2, 3})
    assert set(validation_2018).issubset({4, 5})
