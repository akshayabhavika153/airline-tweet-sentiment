import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from tweet_sentiment.app import add_to_feed, classify, feed_table, mood_summary  # noqa: E402
from tweet_sentiment.predict import SentimentModel  # noqa: E402


@pytest.fixture
def models(tiny_model):
    model = SentimentModel(tiny_model, max_length=16, device="cpu")
    return {"original": model, "fine-tuned": model}


def test_predict_proba_sums_to_one(tiny_model):
    probs = SentimentModel(tiny_model, max_length=16, device="cpu").predict_proba(["great crew"])
    assert set(probs[0]) == {"negative", "neutral", "positive"}
    assert sum(probs[0].values()) == pytest.approx(1, abs=1e-3)


def test_classify(models):
    assert classify(models, "   ") == {}
    assert set(classify(models, "@united my bag is lost")) == {"original", "fine-tuned"}


def test_feed_order_and_blank_input(models):
    feed = add_to_feed(models, "first comment", [])
    feed = add_to_feed(models, "  ", feed)
    feed = add_to_feed(models, "second comment", feed)
    assert [row["comment"] for row in feed] == ["first comment", "second comment"]
    assert list(feed_table(feed)["comment"]) == ["second comment", "first comment"]
    assert "fine-tuned sentiment" in feed[0]


def test_mood_summary(models):
    feed = add_to_feed(models, "b", add_to_feed(models, "a", []))
    assert mood_summary(feed, "fine-tuned")["share (%)"].sum() == pytest.approx(100)
    assert mood_summary([], "fine-tuned")["share (%)"].sum() == 0


def test_build_app(models):
    pytest.importorskip("gradio")
    from tweet_sentiment.app import build_app

    assert build_app(models) is not None
