"""Shared fixtures: a tiny randomly initialised model and a small synthetic dataset.

Both are created locally, so the test suite needs no network access or GPU.
"""

import pandas as pd
import pytest

LABELS = {0: "negative", 1: "neutral", 2: "positive"}
VOCAB = ["<pad>", "<unk>", "<s>", "</s>", "@user", "http", "my", "bag", "is", "lost", "great",
         "crew", "flight", "delayed", "again", "what", "time", "boarding", "the", "late",
         "thanks", "love", "hate", "ok", "bad", "good", "!", "?", "."]


@pytest.fixture
def tiny_model(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import (
        PreTrainedTokenizerFast,
        RobertaConfig,
        RobertaForSequenceClassification,
    )

    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(VOCAB)}, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    path = tmp_path / "tiny_model"
    PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", unk_token="<unk>",
                            bos_token="<s>", eos_token="</s>").save_pretrained(path)
    config = RobertaConfig(vocab_size=len(VOCAB), hidden_size=16, num_hidden_layers=2,
                           num_attention_heads=2, intermediate_size=32,
                           max_position_embeddings=80, pad_token_id=0, num_labels=3,
                           id2label=LABELS, label2id={v: k for k, v in LABELS.items()})
    RobertaForSequenceClassification(config).save_pretrained(path)
    return path


@pytest.fixture
def tiny_config(tmp_path, tiny_model):
    """Twenty tweets spread over 17-24 Feb and a config pointing at the tiny model."""
    texts = ["@united my bag is lost", "@united great crew!", "@delta what time boarding?",
             "@united flight delayed again", "@delta thanks love the crew"]
    labels = ["negative", "positive", "neutral", "negative", "positive"]
    rows = [(i, "United", labels[i % 5], f"{texts[i % 5]} {i}",
             f"2015-02-{17 + i * 8 // 20} 10:00:00 -0800") for i in range(20)]
    csv = tmp_path / "Tweets.csv"
    pd.DataFrame(rows, columns=["tweet_id", "airline", "airline_sentiment", "text",
                                "tweet_created"]).to_csv(csv, index=False)
    return {
        "data": {"csv_path": str(csv), "timezone": "America/New_York",
                 "train_end": "2015-02-21", "val_day": "2015-02-22",
                 "test_start": "2015-02-23"},
        "model": {"base": str(tiny_model), "max_length": 16},
        "train": {"epochs": 2, "batch_size": 4, "learning_rate": 1e-3, "weight_decay": 0.0,
                  "warmup_fraction": 0.1, "seed": 7, "output_dir": str(tmp_path / "out")},
    }
