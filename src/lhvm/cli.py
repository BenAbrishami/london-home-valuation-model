"""Run the whole comparison: lhvm data/*.csv"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .data import DEFAULT_DISTRICTS, load
from .model import Baseline, ValuationModel, score, score_by, score_by_confidence, split_by_time


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--districts", nargs="+", default=list(DEFAULT_DISTRICTS))
    parser.add_argument("--test-months", type=int, default=6)
    parser.add_argument("--out", type=Path, default=Path("reports"))
    args = parser.parse_args()

    df = load(args.files, tuple(args.districts))
    train, test = split_by_time(df, args.test_months)
    print(f"{len(train):,} sales to learn from, {len(test):,} later sales to test on")

    ranges = ValuationModel().fit(train).predict_range(test)
    predictions = {
        "Baseline": Baseline().fit(train).predict(test),
        "Model": ranges["estimate"].to_numpy(),
    }
    summary = pd.DataFrame({name: score(test["price"], p) for name, p in predictions.items()}).T.astype({"sales": int})
    by_area = score_by(test, predictions["Model"], "outcode")
    by_type = score_by(test, predictions["Model"], "property_type")
    by_confidence = score_by_confidence(test, ranges)
    for table in (summary, by_confidence, by_type, by_area):
        print("\n", table.to_string())
    inside = test["price"].between(ranges["low"], ranges["high"]).mean()
    print(f"\n{inside:.1%} of sales fell inside the model's range (it aims for 80%)")

    args.out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out / "summary.csv")
    by_area.to_csv(args.out / "by_area.csv")
    by_type.to_csv(args.out / "by_type.csv")
    by_confidence.to_csv(args.out / "by_confidence.csv")
    if not by_area.empty:
        errors = by_area["typical_error_pct"]
        ax = errors.plot.barh(figsize=(8, 0.32 * len(errors) + 1.4), color="#2f6f73", width=0.7)
        ax.bar_label(ax.containers[0], fmt="%.0f%%", padding=4, fontsize=9)
        ax.invert_yaxis()
        ax.set(xlabel="", ylabel="", xticks=[])
        ax.set_title("Typical error by postcode area", loc="left", fontsize=12)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        plt.tight_layout()
        plt.savefig(args.out / "error_by_area.png", dpi=160)


if __name__ == "__main__":
    main()
