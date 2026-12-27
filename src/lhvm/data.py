"""Load and clean HM Land Registry Price Paid Data."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# The yearly files have no header row.
COLUMNS = [
    "transaction_id", "price", "date", "postcode", "property_type", "new_build",
    "tenure", "paon", "saon", "street", "locality", "town", "district", "county",
    "category", "record_status",
]
KEEP = ["price", "date", "postcode", "property_type", "new_build", "tenure", "district", "category"]
# The search tool's CSV has a header row and different names.
REPORT_NAMES = {
    "price_paid": "price", "deed_date": "date", "estate_type": "tenure",
    "transaction_category": "category",
}
TYPE_NAMES = {"D": "Detached", "S": "Semi-detached", "T": "Terraced", "F": "Flat"}
DEFAULT_DISTRICTS = ("BARNET", "HARINGEY")


def _read(path: Path):
    """Yield chunks from a yearly file or from a CSV made by the Price Paid search tool."""
    with open(path, encoding="utf-8") as handle:
        has_header = "price_paid" in handle.readline()
    if has_header:
        yield pd.read_csv(path).rename(columns=REPORT_NAMES)[KEEP]
    else:
        yield from pd.read_csv(path, header=None, names=COLUMNS, usecols=KEEP, chunksize=200_000)


def load(paths: list[Path], districts: tuple[str, ...] = DEFAULT_DISTRICTS) -> pd.DataFrame:
    """Read the files in chunks, keeping only the chosen districts."""
    wanted = {d.upper() for d in districts}
    parts = [
        chunk[chunk["district"].str.upper().isin(wanted)]
        for path in paths
        for chunk in _read(path)
    ]
    return clean(pd.concat(parts, ignore_index=True))


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep ordinary full-price home sales with a usable postcode."""
    df = raw.copy()
    df["date"] = pd.to_datetime(df["date"])
    # Category A is a standard sale. Category B covers repossessions, transfers and buy-to-lets.
    df = df[(df["category"] == "A") & df["property_type"].isin(TYPE_NAMES) & df["postcode"].notna()]
    df = df[df["price"].between(50_000, 10_000_000)]
    parts = df["postcode"].str.strip().str.upper().str.split(r"\s+", n=1, expand=True)
    df["postcode"] = parts[0] + " " + parts[1]
    df["outcode"] = parts[0]
    df["sector"] = parts[0] + " " + parts[1].str[0]
    df["property_type"] = df["property_type"].map(TYPE_NAMES)
    df["new_build"] = df["new_build"].eq("Y")
    df["leasehold"] = df["tenure"].eq("L")
    return df.drop(columns=["category", "tenure"]).dropna(subset=["sector"]).sort_values("date", ignore_index=True)
