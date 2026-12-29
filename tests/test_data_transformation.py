from __future__ import annotations

from pathlib import Path

from src.f1_podium_prediction.components.data_transformation import DataTransformer
from src.f1_podium_prediction.configuration import DataConfig, FeatureConfig


def test_preprocessor_builds() -> None:
    data_config = DataConfig(
        raw_dir=Path("data/raw"),
        processed_dir=Path("data/processed"),
        train_path=Path("data/processed/train.csv"),
        test_path=Path("data/processed/test.csv"),
        required_files=[],
    )

    feature_config = FeatureConfig(
        target="is_podium",
        test_start_year=2018,
        numeric_features=["year", "grid"],
        categorical_features=["driverRef"],
    )

    transformer = DataTransformer(data_config, feature_config)
    preprocessor = transformer.get_preprocessor()

    assert len(preprocessor.transformers) == 2