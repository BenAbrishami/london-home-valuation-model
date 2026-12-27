"""Tests use made-up sales, so they prove the code works, not that the model is accurate."""

import numpy as np
import pandas as pd
import pytest

from lhvm.data import COLUMNS, clean, load
from lhvm.model import Baseline, ValuationModel, score, score_by, score_by_confidence, split_by_time


@pytest.fixture
def raw() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    n = 6000
    out = rng.choice(["N3", "N12", "NW4"], n)
    sector = rng.integers(1, 5, n)
    kind = rng.choice(list("DSTF"), n)
    level = pd.Series(out).map({"N3": 13.3, "N12": 13.1, "NW4": 13.2}) + sector * 0.08
    level += pd.Series(kind).map({"D": 0.7, "S": 0.4, "T": 0.2, "F": -0.2})
    return pd.DataFrame({
        "transaction_id": [f"t{i}" for i in range(n)],
        "price": np.exp(level + rng.normal(0, 0.12, n)).round(-3).astype(int),
        "date": pd.Timestamp("2023-01-01") + pd.to_timedelta(rng.integers(0, 1090, n), unit="D"),
        "postcode": [f"{o} {s}AA" for o, s in zip(out, sector)],
        "property_type": kind, "new_build": "N", "tenure": np.where(kind == "F", "L", "F"),
        "paon": "1", "saon": "", "street": "X", "locality": "", "town": "LONDON",
        "district": "BARNET", "county": "GREATER LONDON", "category": "A", "record_status": "A",
    })


def test_clean_removes_unusual_sales(raw):
    raw.loc[0, "category"] = "B"
    raw.loc[1, "property_type"] = "O"
    raw.loc[2, "postcode"] = None
    raw.loc[3, "price"] = 1
    assert len(clean(raw)) == len(raw) - 4


def test_postcode_parts(raw):
    row = clean(raw.assign(postcode="nw4 2ab")).iloc[0]
    assert (row["outcode"], row["sector"]) == ("NW4", "NW4 2")


def test_load_keeps_only_chosen_district(raw, tmp_path):
    raw.loc[:99, "district"] = "LEEDS"
    path = tmp_path / "pp.csv"
    raw[COLUMNS].to_csv(path, header=False, index=False)
    assert len(load([path], ("Barnet",))) == len(raw) - 100


def test_split_has_no_overlap(raw):
    train, test = split_by_time(clean(raw))
    assert train["date"].max() < test["date"].min()


def test_later_prices_cannot_change_predictions(raw):
    train, test = split_by_time(clean(raw))
    model = ValuationModel().fit(train)
    before = model.predict(test)
    assert np.allclose(before, model.predict(test.assign(price=1)))


def test_model_beats_baseline_when_streets_differ(raw):
    train, test = split_by_time(clean(raw))
    base = score(test["price"], Baseline().fit(train).predict(test))
    model = score(test["price"], ValuationModel().fit(train).predict(test))
    assert model["typical_error_pct"] < base["typical_error_pct"]


def test_unknown_area_still_gets_a_price(raw):
    train, test = split_by_time(clean(raw))
    odd = test.head(3).assign(outcode="ZZ9", sector="ZZ9 9", postcode="ZZ9 9ZZ")
    for predictor in (Baseline().fit(train), ValuationModel().fit(train)):
        assert np.isfinite(predictor.predict(odd)).all()


def test_score():
    result = score(pd.Series([100, 100, 100]), np.array([105, 115, 150]))
    assert result == {"sales": 3, "typical_error_pct": 15.0, "within_10_pct": 33.3, "within_20_pct": 66.7}


def test_small_groups_are_left_out(raw):
    _, test = split_by_time(clean(raw))
    assert score_by(test, test["price"].to_numpy(), "outcode", min_sales=10**6).empty


def test_reads_search_tool_csv(raw, tmp_path):
    names = {"price": "price_paid", "date": "deed_date", "tenure": "estate_type", "category": "transaction_category"}
    path = tmp_path / "ppd_data.csv"
    raw.rename(columns=names).to_csv(path, index=False)
    assert len(load([path], ("Barnet",))) == len(raw)


def test_range_holds_most_sales(raw):
    train, test = split_by_time(clean(raw))
    ranges = ValuationModel().fit(train).predict_range(test)
    assert 0.7 < test["price"].between(ranges["low"], ranges["high"]).mean() < 0.9
    assert score_by_confidence(test, ranges)["sales"].sum() == len(test)
