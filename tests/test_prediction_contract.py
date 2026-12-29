import pandas as pd

from src.f1_podium_prediction.predictor import PodiumPredictor


def test_predict_frame_contract(monkeypatch) -> None:
    config = __import__(
        "src.f1_podium_prediction.configuration", fromlist=["load_config"]
    ).load_config()
    predictor = PodiumPredictor(config)
    test = pd.read_csv(config.data.test_path)
    result = predictor.predict_frame(test.head(20))
    assert result["podium_probability"].between(0, 1).all()
    assert result["podium_probability"].is_monotonic_decreasing