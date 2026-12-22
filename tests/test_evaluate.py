import json

import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from tweet_sentiment.evaluate import evaluate, score  # noqa: E402
from tweet_sentiment.predict import SentimentModel  # noqa: E402
from tweet_sentiment.seeds import run_seeds  # noqa: E402
from tweet_sentiment.train import train  # noqa: E402


def test_score():
    result = score(["negative", "negative", "positive", "neutral"],
                   ["negative", "positive", "positive", "neutral"])
    assert result["accuracy"] == 0.75
    assert result["per_class"]["negative"]["recall"] == 0.5
    assert result["confusion_matrix"] == [[1, 0, 1], [0, 1, 0], [0, 0, 1]]


def test_predict_is_batch_independent(tiny_model):
    model = SentimentModel(tiny_model, max_length=16, device="cpu")
    out = model.predict(["@united my bag is lost https://t.co/x"] * 5, batch_size=2)
    assert len(out) == 5
    assert len(set(out)) == 1
    label, conf = out[0]
    assert label in {"negative", "neutral", "positive"} and 0 < conf <= 1


def test_evaluate_writes_reports(tiny_config, tmp_path):
    reports = tmp_path / "reports"
    results = evaluate(tiny_config, train(tiny_config), reports)
    assert set(results) == {"baseline (always negative)", "original", "fine-tuned"}
    for name in ("evaluation.json", "evaluation.md", "confusion_matrices.png", "errors.csv"):
        assert (reports / name).exists(), name
    n = json.loads((reports / "evaluation.json").read_text())["test_tweets"]
    assert sum(map(sum, results["fine-tuned"]["confusion_matrix"])) == n
    errors = pd.read_csv(reports / "errors.csv")
    assert (errors["predicted"] != errors["airline_sentiment"]).all()


def test_run_seeds(tiny_config, tmp_path):
    summary = run_seeds(tiny_config, [1, 2], models_root=tmp_path / "models",
                        reports_dir=tmp_path / "reports")
    assert [r["seed"] for r in summary["runs"]] == [1, 2]
    assert set(summary["test_macro_f1"]) == {"mean", "sd", "min", "max"}
    assert (tmp_path / "reports" / "seeds.md").exists()
    assert not (tmp_path / "models" / "seed_1").exists()
