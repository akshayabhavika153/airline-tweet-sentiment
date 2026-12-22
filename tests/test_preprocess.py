import pytest

from tweet_sentiment.preprocess import clean_tweet


@pytest.mark.parametrize(("raw", "expected"), [
    ("@united my flight is late", "@user my flight is late"),
    ("see https://t.co/abc123 now", "see http now"),
    ("#Happy #new_year", "Happy new_year"),
    ("Tom &amp; Jerry", "Tom & Jerry"),
    ("soooooooo   good", "sooo good"),
    ("not happy 😡!!!", "not happy 😡!!!"),
])
def test_clean_tweet(raw, expected):
    assert clean_tweet(raw) == expected


def test_clean_tweet_is_idempotent():
    once = clean_tweet("@a wow https://x.y #cool sooooo")
    assert clean_tweet(once) == once
