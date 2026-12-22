import pandas as pd
import pytest

from tweet_sentiment.data import describe_splits, load_tweets, time_split

DATES = {"train_end": "2015-02-21", "val_day": "2015-02-22", "test_start": "2015-02-23"}


@pytest.fixture
def tiny_csv(tmp_path):
    rows = [
        (1, "United", "negative", "@united my bag is lost", "2015-02-20 10:00:00 -0800"),
        (2, "United", "positive", "@united great crew!", "2015-02-21 10:00:00 -0800"),
        (3, "Delta", "neutral", "@delta what time is boarding?", "2015-02-22 10:00:00 -0800"),
        (4, "United", "negative", "@united flight delayed again", "2015-02-23 10:00:00 -0800"),
        (5, "Delta", "positive", "@delta great crew!", "2015-02-24 10:00:00 -0800"),
    ]
    path = tmp_path / "Tweets.csv"
    pd.DataFrame(rows, columns=["tweet_id", "airline", "airline_sentiment", "text",
                                "tweet_created"]).to_csv(path, index=False)
    return path


def test_load_adds_columns(tiny_csv):
    df = load_tweets(tiny_csv)
    assert {"created", "clean_text"} <= set(df.columns)
    assert df["clean_text"].iloc[0] == "@user my bag is lost"
    assert str(df["created"].dt.tz) == "America/New_York"


def test_split_is_chronological_and_removes_duplicates(tiny_csv):
    splits = time_split(load_tweets(tiny_csv), **DATES)
    assert list(splits["train"]["tweet_id"]) == [1, 2]
    assert list(splits["val"]["tweet_id"]) == [3]
    # tweet 5 has the same cleaned text as tweet 2
    assert list(splits["test"]["tweet_id"]) == [4]


def test_splits_do_not_overlap(tiny_csv):
    ids = [set(s["tweet_id"]) for s in time_split(load_tweets(tiny_csv), **DATES).values()]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])


def test_dates_must_be_ordered(tiny_csv):
    with pytest.raises(ValueError, match="in order"):
        time_split(load_tweets(tiny_csv), "2015-02-23", "2015-02-22", "2015-02-21")


def test_empty_split_raises(tiny_csv):
    with pytest.raises(ValueError, match="empty"):
        time_split(load_tweets(tiny_csv), "2015-02-21", "2015-02-22", "2015-03-01")


def test_missing_columns_raise(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"text": ["hi"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing column"):
        load_tweets(path)


def test_describe_splits(tiny_csv):
    table = describe_splits(time_split(load_tweets(tiny_csv), **DATES))
    assert list(table.index) == ["train", "val", "test"]
    assert table.loc["train", "tweets"] == 2
