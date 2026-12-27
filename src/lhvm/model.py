"""A simple baseline and a model, compared on later sales neither has seen."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor


def split_by_time(df: pd.DataFrame, test_months: int = 6) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on older sales, test on newer ones. A random split would leak the future."""
    cutoff = df["date"].max() - pd.DateOffset(months=test_months)
    return df[df["date"] <= cutoff].copy(), df[df["date"] > cutoff].copy()


@dataclass
class Baseline:
    """What an agent might do quickly: the recent median for that area and type."""

    window_months: int = 12
    tables: list[tuple[list[str], pd.Series]] = field(default_factory=list)
    overall: float = 0.0

    def fit(self, train: pd.DataFrame) -> "Baseline":
        recent = train[train["date"] > train["date"].max() - pd.DateOffset(months=self.window_months)]
        self.overall = float(recent["price"].median())
        self.tables = [
            (keys, recent.groupby(keys)["price"].median())
            for keys in (["outcode", "property_type"], ["property_type"])
        ]
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        out = pd.Series(np.nan, index=df.index)
        for keys, table in self.tables:
            index = pd.MultiIndex.from_frame(df[keys]) if len(keys) > 1 else df[keys[0]]
            out = out.fillna(pd.Series(table.reindex(index).to_numpy(), index=df.index))
        return out.fillna(self.overall).to_numpy()


LEVELS = ("outcode_kind", "sector_kind", "postcode_kind")


@dataclass
class ValuationModel:
    """Gradient boosting on log price, using what nearby homes of the same kind sold for."""

    # How many sales a wider area counts for when a smaller area has few of its own.
    smoothing: tuple[float, float, float] = (20.0, 10.0, 3.0)
    folds: int = 10
    seed: int = 0

    @staticmethod
    def _keys(df: pd.DataFrame) -> pd.DataFrame:
        kind = pd.Series(np.where(df["property_type"] == "Flat", " flat", " house"), index=df.index)
        return pd.DataFrame({
            "kind": kind, "outcode_kind": df["outcode"] + kind,
            "sector_kind": df["sector"] + kind, "postcode_kind": df["postcode"] + kind,
        })

    def _levels(self, known: pd.DataFrame, target: pd.DataFrame) -> pd.DataFrame:
        """Average log price around each home, each level leaning on the wider one above it."""
        source, keys, log_price = self._keys(known), self._keys(target), np.log(known["price"])
        level = keys["kind"].map(log_price.groupby(source["kind"]).mean()).fillna(log_price.mean()).to_numpy()
        out = {}
        for name, weight in zip(LEVELS, self.smoothing):
            groups = log_price.groupby(source[name])
            total = keys[name].map(groups.sum()).fillna(0).to_numpy()
            count = keys[name].map(groups.count()).fillna(0).to_numpy()
            level = (total + level * weight) / (count + weight)
            out[name] = level
        return pd.DataFrame({**out, "postcode_sales": count}, index=target.index)

    def _features(self, df: pd.DataFrame, levels: pd.DataFrame) -> pd.DataFrame:
        return levels.assign(
            property_type=pd.Categorical(df["property_type"], categories=self.types),
            new_build=df["new_build"].astype(int),
            leasehold=df["leasehold"].astype(int),
            months=(df["date"] - self.start).dt.days / 30.44,
        )

    def _regressor(self, **options) -> HistGradientBoostingRegressor:
        return HistGradientBoostingRegressor(
            learning_rate=0.05, min_samples_leaf=40, categorical_features=["property_type"],
            early_stopping=False, random_state=self.seed, **options,
        )

    def fit(self, train: pd.DataFrame) -> "ValuationModel":
        self.train = train
        self.start = train["date"].min()
        self.types = sorted(train["property_type"].unique())
        # A home's own price must not feed its own area average, or the model learns to cheat.
        fold = np.random.default_rng(self.seed).integers(0, self.folds, len(train))
        levels = pd.concat([
            self._levels(train[fold != i], train[fold == i]) for i in range(self.folds) if (fold == i).any()
        ]).loc[train.index]
        x, y = self._features(train, levels), np.log(train["price"])
        self.middle = self._regressor(loss="absolute_error", max_iter=300).fit(x, y)
        self.low, self.high = (
            self._regressor(loss="quantile", quantile=q, max_iter=200, max_leaf_nodes=15).fit(x, y)
            for q in (0.1, 0.9)
        )
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.predict_range(df)["estimate"].to_numpy()

    def predict_range(self, df: pd.DataFrame) -> pd.DataFrame:
        """An estimate with a range that aims to hold 8 sales in 10."""
        x = self._features(df, self._levels(self.train, df))
        low, high = np.exp(self.low.predict(x)), np.exp(self.high.predict(x))
        return pd.DataFrame({
            "estimate": np.exp(self.middle.predict(x)),
            "low": np.minimum(low, high), "high": np.maximum(low, high),
        }, index=df.index)


def score(actual: pd.Series, predicted: np.ndarray) -> dict[str, float]:
    """Errors a client would understand."""
    error = np.abs(predicted - actual.to_numpy()) / actual.to_numpy()
    return {
        "sales": len(actual),
        "typical_error_pct": round(float(np.median(error)) * 100, 1),
        "within_10_pct": round(float((error <= 0.10).mean()) * 100, 1),
        "within_20_pct": round(float((error <= 0.20).mean()) * 100, 1),
    }


def score_by(test: pd.DataFrame, predicted: np.ndarray, key: str, min_sales: int = 30) -> pd.DataFrame:
    """Error for each area or type, leaving out groups too small to judge."""
    frame = test.assign(predicted=predicted)
    rows = {
        name: score(group["price"], group["predicted"].to_numpy())
        for name, group in frame.groupby(key) if len(group) >= min_sales
    }
    columns = ["sales", "typical_error_pct", "within_10_pct", "within_20_pct"]
    table = pd.DataFrame.from_dict(rows, orient="index", columns=columns)
    return table.rename_axis(key).sort_values("typical_error_pct")


def score_by_confidence(test: pd.DataFrame, ranges: pd.DataFrame, groups: int = 4) -> pd.DataFrame:
    """Error for homes the model is surest about, down to those it is least sure about."""
    width = ranges["high"] / ranges["low"]
    names = [f"{i} of {groups}" for i in range(1, groups + 1)]
    names[0] += " (surest)"
    names[-1] += " (least sure)"
    group = pd.cut(width.rank(method="first", pct=True), groups, labels=names)
    rows = {n: score(test["price"][group == n], ranges["estimate"][group == n].to_numpy()) for n in names}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("confidence")
