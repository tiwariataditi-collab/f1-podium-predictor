from __future__ import annotations

import numpy as np
import pandas as pd


class SeasonWalkForwardSplit:
    """Expanding-window validation by season."""

    def __init__(self, years: list[int]) -> None:
        self.years = list(years)

    def split(self, X, y=None, groups=None):
        season = np.asarray(groups)
        for year in self.years:
            train = np.where(season < year)[0]
            validate = np.where(season == year)[0]
            if len(train) and len(validate):
                yield train, validate

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return len(self.years)


def race_level_metrics(frame: pd.DataFrame, score_col: str, race_col: str = "raceId",
                       pos_col: str = "positionOrder") -> dict[str, float]:
    hits: list[int] = []
    exact: list[bool] = []
    wins: list[bool] = []
    for _, race in frame.groupby(race_col):
        top3 = race.nlargest(3, score_col)
        n = int((top3[pos_col] <= 3).sum())
        hits.append(n)
        exact.append(n == 3)
        wins.append(bool(race.loc[race[score_col].idxmax(), pos_col] == 1))
    return {
        "top3_hits_of_3": float(np.mean(hits)),
        "exact_podium_pct": 100 * float(np.mean(exact)),
        "winner_acc_pct": 100 * float(np.mean(wins)),
    }
