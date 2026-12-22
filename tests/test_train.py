import json

import numpy as np
import pandas as pd
import pytest
import yaml

pytest.importorskip("torch")
pytest.importorskip("transformers")

from tweet_sentiment.train import TweetDataset, compute_metrics, train  # noqa: E402


def test_compute_metrics():
    logits = np.array([[5, 0, 0], [0, 5, 0], [0, 0, 5], [5, 0, 0]])
    metrics = compute_metrics((logits, np.array([0, 1, 2, 2])))
    assert metrics["accuracy"] == 0.75
    assert 0 < metrics["macro_f1"] < 1


def test_dataset_maps_labels(tiny_model):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tiny_model)
    frame = pd.DataFrame({"clean_text": ["@user my bag is lost", "great crew"],
                          "airline_sentiment": ["negative", "positive"]})
    ds = TweetDataset(frame, tokenizer, {"negative": 0, "neutral": 1, "positive": 2}, 16)
    assert len(ds) == 2
    assert (ds[0]["labels"], ds[1]["labels"]) == (0, 2)
    assert "input_ids" in ds[0]


def test_train_writes_artifacts(tiny_config):
    out = train(tiny_config)
    assert (out / "config.json").exists()
    assert (out / "tokenizer.json").exists()
    assert not (out / "checkpoints").exists()
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["seed"] == 7
    assert set(metrics["best_val"]) == {"accuracy", "macro_f1", "loss"}
    assert any("eval_macro_f1" in h for h in metrics["history"])
    assert yaml.safe_load((out / "config_used.yaml").read_text())["train"]["seed"] == 7


def test_seed_and_output_dir_overrides(tiny_config, tmp_path):
    out = train(tiny_config, seed=3, output_dir=tmp_path / "seed3")
    assert out == tmp_path / "seed3"
    assert json.loads((out / "metrics.json").read_text())["seed"] == 3


def test_training_is_reproducible(tiny_config, tmp_path):
    a = train(tiny_config, output_dir=tmp_path / "a")
    b = train(tiny_config, output_dir=tmp_path / "b")
    read = lambda p: json.loads((p / "metrics.json").read_text())["best_val"]  # noqa: E731
    assert read(a) == read(b)
