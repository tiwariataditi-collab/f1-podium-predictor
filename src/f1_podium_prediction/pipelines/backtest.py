from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline

from src.f1_podium_prediction.components.backtest import race_level_metrics
from src.f1_podium_prediction.components.data_transformation import DataTransformer
from src.f1_podium_prediction.components.model_trainer import ModelTrainer
from src.f1_podium_prediction.configuration import load_config
from src.f1_podium_prediction.logger import get_logger


def run_backtest(config_path: str = "configs/config.yml") -> pd.DataFrame:
    """Compare fixed candidate configurations on strictly later seasons."""
    config = load_config(config_path)
    logger = get_logger(__name__, config.logging.log_file)
    full = pd.read_csv(config.data.processed_dir / "features_full.csv")
    transformer = DataTransformer(config.data, config.features)
    candidates = ModelTrainer(config, transformer.get_preprocessor())._candidate_models()
    target = config.features.target
    features = config.features.model_features
    rows: list[dict] = []

    for year in range(config.features.backtest_start_year, int(full["year"].max()) + 1):
        train = full[
            (full["year"] >= config.features.train_start_year)
            & (full["year"] < year)
        ]
        test = full[full["year"] == year]
        if train.empty or test.empty:
            continue

        for model_name, (estimator, _) in candidates.items():
            if not config.training.models.get(model_name, {}).get("enabled", True):
                continue
            pipeline = Pipeline([
                ("preprocessor", transformer.get_preprocessor()),
                ("model", estimator),
            ])
            pipeline.fit(train[features], train[target])
            scores = pipeline.predict_proba(test[features])[:, 1]
            race_frame = test.copy()
            race_frame["score"] = scores
            metrics = race_level_metrics(race_frame, "score", pos_col="positionOrder")
            row = {
                "year": year,
                "model": model_name,
                "average_precision": float(average_precision_score(test[target], scores)),
                "roc_auc": float(roc_auc_score(test[target], scores)),
                **metrics,
            }
            rows.append(row)
            logger.info(
                "Backtest %d %s | AP=%.3f hits=%.2f winner=%.1f%%",
                year, model_name, row["average_precision"],
                row["top3_hits_of_3"], row["winner_acc_pct"],
            )

        grid = test.copy()
        grid["score"] = -grid["grid"].fillna(999)
        grid_metrics = race_level_metrics(grid, "score", pos_col="positionOrder")
        rows.append({"year": year, "model": "grid_baseline", **grid_metrics})

    comparison = pd.DataFrame(rows)
    Path("reports").mkdir(parents=True, exist_ok=True)
    comparison.to_csv("reports/backtest_by_season.csv", index=False)
    from src.f1_podium_prediction.utils import save_json
    save_json(comparison.to_dict(orient="records"), Path("reports/backtest_by_season.json"))
    return comparison


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run season walk-forward backtest")
    parser.add_argument("--config", default="configs/config.yml")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_backtest(args.config)
