from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
import sklearn
import xgboost
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV

from src.f1_podium_prediction.components.backtest import SeasonWalkForwardSplit, race_level_metrics
from src.f1_podium_prediction.configuration import AppConfig
from src.f1_podium_prediction.logger import get_logger
from src.f1_podium_prediction.utils import save_object


@dataclass
class TrainedModelResult:
    best_model_name: str
    best_score: float
    best_pipeline: Any
    comparison: pd.DataFrame


class ModelTrainer:
    """Select models only on time-aware validation, never on the hold-out."""

    def __init__(self, config: AppConfig, preprocessor) -> None:
        self.config = config
        self.preprocessor = preprocessor
        self.logger = get_logger(__name__, config.logging.log_file)

    def _candidate_models(self) -> dict[str, tuple[Any, dict[str, list[Any]]]]:
        random_state = self.config.project.random_state
        candidates: dict[str, tuple[Any, dict[str, list[Any]]]] = {
            "logistic_regression": (
                LogisticRegression(max_iter=1000, random_state=random_state),
                {"model__C": [0.2, 1.0, 3.0]},
            ),
            "random_forest": (
                RandomForestClassifier(n_estimators=350, n_jobs=-1, random_state=random_state),
                {"model__max_depth": [8, 14, None], "model__min_samples_leaf": [3, 6]},
            ),
            "gradient_boosting": (
                GradientBoostingClassifier(random_state=random_state),
                {"model__learning_rate": [0.04, 0.08], "model__max_depth": [2, 3]},
            ),
            "xgboost": (
                xgboost.XGBClassifier(
                    objective="binary:logistic", eval_metric="logloss",
                    n_jobs=-1, random_state=random_state,
                ),
                {"model__n_estimators": [200, 300], "model__max_depth": [3, 4],
                 "model__learning_rate": [0.05, 0.1]},
            ),
        }
        for name in candidates:
            configured = self.config.training.models.get(name, {})
            param_grid = configured.get("param_grid")
            if isinstance(param_grid, dict):
                candidates[name] = (candidates[name][0], param_grid)
        return candidates

    def _make_pipeline(self, estimator):
        from sklearn.pipeline import Pipeline
        return Pipeline([("preprocessor", self.preprocessor), ("model", estimator)])

    def train_and_select(self, train: pd.DataFrame, test: pd.DataFrame) -> TrainedModelResult:
        features = self.config.features.model_features
        target = self.config.features.target
        X_train = train[features]
        y_train = train[target]
        validation_years = list(range(
            max(self.config.features.backtest_start_year, int(train["year"].min())),
            int(test["year"].min()),
        ))
        validation_years = [year for year in validation_years if year in train["year"].unique()]
        if not validation_years:
            validation_years = sorted(train["year"].unique())[-3:]
        splitter = SeasonWalkForwardSplit(validation_years)

        results: list[dict[str, Any]] = []
        trained: dict[str, Any] = {}

        for name, (estimator, param_grid) in self._candidate_models().items():
            model_config = self.config.training.models.get(name, {})
            if not model_config.get("enabled", True):
                continue
            pipeline = self._make_pipeline(estimator)
            if self.config.training.tune:
                search = GridSearchCV(
                    pipeline, param_grid=param_grid,
                    scoring=self.config.training.scoring,
                    cv=splitter, n_jobs=-1, refit=True,
                )
                search.fit(X_train, y_train, groups=train["year"].to_numpy())
                model = search.best_estimator_
                mean_ap = float(search.best_score_)
            else:
                model = pipeline.fit(X_train, y_train)
                mean_ap = float("nan")

            fold_frames = []
            fold_ap_scores = []
            for train_indices, validation_indices in splitter.split(
                X_train, y_train, groups=train["year"].to_numpy()
            ):
                fold_model = clone(model)
                fold_model.fit(
                    X_train.iloc[train_indices],
                    y_train.iloc[train_indices],
                )
                fold_frame = train.iloc[validation_indices][
                    ["raceId", "positionOrder", target]
                ].copy()
                fold_probability = fold_model.predict_proba(
                    X_train.iloc[validation_indices]
                )[:, 1]
                fold_frame["score"] = fold_probability
                fold_frames.append(fold_frame)
                fold_ap_scores.append(
                    average_precision_score(
                        y_train.iloc[validation_indices],
                        fold_probability,
                    )
                )
            if not self.config.training.tune:
                mean_ap = float(sum(fold_ap_scores) / len(fold_ap_scores))
            race_frame = pd.concat(fold_frames, ignore_index=True)
            race_metrics = race_level_metrics(
                race_frame, "score", pos_col="positionOrder"
            )
            results.append({
                "model": name,
                "mean_walk_forward_ap": mean_ap,
                "winner_accuracy_pct": race_metrics["winner_acc_pct"],
                "top3_hits_of_3": race_metrics["top3_hits_of_3"],
                "exact_podium_pct": race_metrics["exact_podium_pct"],
            })
            trained[name] = model
            self.logger.info(
                "%s walk-forward AP=%.4f winner=%.2f%% hits=%.2f",
                name, mean_ap, race_metrics["winner_acc_pct"],
                race_metrics["top3_hits_of_3"],
            )

        if not results:
            raise ValueError("No enabled models were configured")
        comparison = pd.DataFrame(results).sort_values(
            ["mean_walk_forward_ap", "winner_accuracy_pct"],
            ascending=False,
        ).reset_index(drop=True)
        best_name = str(comparison.iloc[0]["model"])
        best_model = trained[best_name]

        X_test = test[features]
        y_test = test[target]
        test_probability = best_model.predict_proba(X_test)[:, 1]
        holdout_race = test.copy()
        holdout_race["score"] = test_probability
        holdout_metrics = race_level_metrics(
            holdout_race, "score", pos_col="positionOrder"
        )
        holdout_metrics.update({
            "roc_auc": float(roc_auc_score(y_test, test_probability)),
            "average_precision": float(average_precision_score(y_test, test_probability)),
            "brier": float(brier_score_loss(y_test, test_probability)),
            "log_loss": float(log_loss(y_test, test_probability)),
        })

        production_frame = pd.concat([train, test], ignore_index=True)
        production_model = clone(best_model).fit(
            production_frame[features],
            production_frame[target],
        )

        artifact = {
            "model": production_model,
            "holdout_model": best_model,
            "features": features,
            "target": target,
            "best_model_name": best_name,
            "comparison": comparison.to_dict(orient="records"),
            "holdout_metrics": holdout_metrics,
            "trained_through_year": int(production_frame["year"].max()),
            "calibrated": False,
            "sklearn_version": sklearn.__version__,
            "xgboost_version": xgboost.__version__,
            "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
        }
        save_object(artifact, self.config.artifacts.model_path)
        save_object(artifact, self.config.artifacts.legacy_model_path)

        comparison_path = self.config.artifacts.model_comparison_path
        comparison_path.parent.mkdir(parents=True, exist_ok=True)
        comparison.to_csv(comparison_path, index=False)
        from src.f1_podium_prediction.utils import save_json
        save_json(holdout_metrics, self.config.artifacts.metrics_path)
        self.logger.info("Best model selected: %s", best_name)
        return TrainedModelResult(best_name, float(comparison.iloc[0]["mean_walk_forward_ap"]),
                                  best_model, comparison)
