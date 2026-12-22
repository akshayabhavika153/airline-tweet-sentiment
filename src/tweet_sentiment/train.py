"""Fine-tune the base model on the training split.

Usage:
    tweet-sentiment train --config config.yaml [--seed N] [--output-dir DIR]

The output directory receives the model and tokenizer, ``metrics.json``
(validation scores and training history) and ``config_used.yaml``.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import transformers
import yaml
from sklearn.metrics import f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from .config import load_config
from .data import describe_splits, load_tweets, time_split

HISTORY_KEYS = ("loss", "eval_loss", "eval_accuracy", "eval_macro_f1")


class TweetDataset(torch.utils.data.Dataset):
    """Tokenised tweets with integer labels."""

    def __init__(self, frame, tokenizer, label2id: dict[str, int], max_length: int):
        self.enc = tokenizer(frame["clean_text"].tolist(), truncation=True, max_length=max_length)
        self.labels = [label2id[label] for label in frame["airline_sentiment"]]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> dict[str, Any]:
        item = {key: values[i] for key, values in self.enc.items()}
        item["labels"] = self.labels[i]
        return item


def compute_metrics(eval_pred) -> dict[str, float]:
    logits, labels = eval_pred
    preds = np.asarray(logits).argmax(axis=-1)
    return {
        "accuracy": float((preds == labels).mean()),
        "macro_f1": float(f1_score(labels, preds, average="macro")),
    }


def train(
    config: dict[str, Any],
    seed: int | None = None,
    output_dir: str | Path | None = None,
    max_train_samples: int | None = None,
) -> Path:
    """Fine-tune the model described by ``config`` and return the output directory."""
    data_cfg, model_cfg, train_cfg = config["data"], config["model"], config["train"]
    seed = train_cfg["seed"] if seed is None else seed
    output_dir = Path(output_dir or train_cfg["output_dir"])
    set_seed(seed)

    df = load_tweets(data_cfg["csv_path"], data_cfg["timezone"])
    splits = time_split(df, data_cfg["train_end"], data_cfg["val_day"], data_cfg["test_start"])
    if max_train_samples:
        splits["train"] = splits["train"].sample(max_train_samples, random_state=seed)
        splits["val"] = splits["val"].sample(min(max_train_samples, len(splits["val"])),
                                             random_state=seed)
    print(describe_splits(splits).to_string(), "\n")

    tokenizer = AutoTokenizer.from_pretrained(model_cfg["base"])
    model = AutoModelForSequenceClassification.from_pretrained(model_cfg["base"])
    label2id = {label: int(i) for i, label in model.config.id2label.items()}
    train_ds = TweetDataset(splits["train"], tokenizer, label2id, model_cfg["max_length"])
    val_ds = TweetDataset(splits["val"], tokenizer, label2id, model_cfg["max_length"])

    steps_per_epoch = math.ceil(len(train_ds) / train_cfg["batch_size"])
    total_steps = steps_per_epoch * train_cfg["epochs"]
    checkpoints = output_dir / "checkpoints"
    args = TrainingArguments(
        output_dir=str(checkpoints),
        num_train_epochs=train_cfg["epochs"],
        learning_rate=float(train_cfg["learning_rate"]),
        per_device_train_batch_size=train_cfg["batch_size"],
        per_device_eval_batch_size=128,
        weight_decay=train_cfg["weight_decay"],
        warmup_steps=int(train_cfg["warmup_fraction"] * total_steps),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        save_total_limit=1,
        fp16=torch.cuda.is_available(),
        logging_steps=max(1, steps_per_epoch // 4),
        report_to="none",
        seed=seed,
        data_seed=seed,
    )
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=DataCollatorWithPadding(tokenizer),
                      compute_metrics=compute_metrics)

    started = time.time()
    trainer.train()
    train_seconds = round(time.time() - started, 1)
    history = [
        {"epoch": round(log["epoch"], 2), **{k: round(log[k], 4) for k in HISTORY_KEYS if k in log}}
        for log in trainer.state.log_history if "loss" in log or "eval_loss" in log
    ]
    best_val = trainer.evaluate()

    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    shutil.rmtree(checkpoints, ignore_errors=True)

    metrics = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "base_model": model_cfg["base"],
        "seed": seed,
        "train_tweets": len(train_ds),
        "val_tweets": len(val_ds),
        "train_seconds": train_seconds,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
        "best_val": {"accuracy": round(best_val["eval_accuracy"], 4),
                     "macro_f1": round(best_val["eval_macro_f1"], 4),
                     "loss": round(best_val["eval_loss"], 4)},
        "history": history,
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    used = {**config, "train": {**train_cfg, "seed": seed, "output_dir": str(output_dir)}}
    (output_dir / "config_used.yaml").write_text(yaml.safe_dump(used, sort_keys=False),
                                                 encoding="utf-8")

    best = metrics["best_val"]
    print(f"\nBest validation: accuracy {best['accuracy']:.3f} | "
          f"macro-F1 {best['macro_f1']:.3f} ({train_seconds}s)")
    print(f"Saved model to {output_dir}")
    return output_dir


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fine-tune the sentiment model.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--seed", type=int, help="override the seed in the config")
    parser.add_argument("--output-dir", help="override the output directory in the config")
    parser.add_argument("--max-train-samples", type=int, help="subsample for quick runs")
    args = parser.parse_args(argv)
    train(load_config(args.config), seed=args.seed, output_dir=args.output_dir,
          max_train_samples=args.max_train_samples)


if __name__ == "__main__":
    main()
