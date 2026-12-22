"""Dataset loading and time-based splitting."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import LABELS
from .preprocess import clean_tweet

REQUIRED_COLUMNS = {"tweet_id", "airline", "airline_sentiment", "text", "tweet_created"}


def load_tweets(csv_path: str | Path, timezone: str = "America/New_York") -> pd.DataFrame:
    """Load the Twitter US Airline Sentiment CSV.

    Adds a timezone-aware ``created`` column and a ``clean_text`` column.
    """
    raw = pd.read_csv(csv_path)

    missing = REQUIRED_COLUMNS - set(raw.columns)
    if missing:
        raise ValueError(f"{csv_path} is missing column(s): {sorted(missing)}")
    unknown = set(raw["airline_sentiment"]) - set(LABELS)
    if unknown:
        raise ValueError(f"Unexpected sentiment label(s): {sorted(unknown)}")

    df = raw[["tweet_id", "airline", "airline_sentiment", "text"]].copy()
    df["negativereason"] = raw.get("negativereason")
    df["created"] = pd.to_datetime(raw["tweet_created"], utc=True).dt.tz_convert(timezone)
    df["clean_text"] = df["text"].map(clean_tweet)
    return df


def time_split(
    df: pd.DataFrame, train_end: str, val_day: str, test_start: str
) -> dict[str, pd.DataFrame]:
    """Split chronologically into train, validation and test sets.

    Test tweets whose cleaned text also appears in train or validation are
    removed to prevent leakage through duplicated tweets.
    """
    if not train_end < val_day < test_start:
        raise ValueError("Dates must be in order: train_end < val_day < test_start")

    day = df["created"].dt.strftime("%Y-%m-%d")
    train = df[day <= train_end]
    val = df[day == val_day]
    test = df[day >= test_start]

    seen = set(train["clean_text"]) | set(val["clean_text"])
    test = test[~test["clean_text"].isin(seen)]

    for name, part in (("train", train), ("val", val), ("test", test)):
        if part.empty:
            raise ValueError(f"The {name} split is empty; check the dates in the config")

    return {"train": train, "val": val, "test": test}


def describe_splits(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Size, date range and label distribution of each split."""
    rows = []
    for name, part in splits.items():
        share = part["airline_sentiment"].value_counts(normalize=True)
        rows.append({
            "split": name,
            "tweets": len(part),
            "from": part["created"].min().strftime("%d %b"),
            "to": part["created"].max().strftime("%d %b"),
            **{label: round(share.get(label, 0.0), 2) for label in LABELS},
        })
    return pd.DataFrame(rows).set_index("split")
