from src.f1_podium_prediction.configuration import load_config


def test_config_loads_temporal_settings() -> None:
    config = load_config()
    assert config.features.train_start_year == 2003
    assert config.features.test_start_year == 2022
    assert config.features.backtest_start_year == 2016
