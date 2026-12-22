"""Evaluate on the held-out test days.

Usage:
    tweet-sentiment evaluate --config config.yaml [--model DIR]

Compares an always-negative baseline, the base model and the fine-tuned model
on the same test tweets and writes ``evaluation.json``, ``evaluation.md``,
``confusion_matrices.png`` and ``errors.csv`` to the reports directory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from . import LABELS  # noqa: E402
from .config import load_config  # noqa: E402
from .data import load_tweets, time_split  # noqa: E402
from .predict import SentimentModel  # noqa: E402


def score(y_true: list[str], y_pred: list[str]) -> dict[str, Any]:
    """Accuracy, macro-F1, per-class metrics and confusion matrix."""
    labels = list(LABELS)
    report = classification_report(y_true, y_pred, labels=labels, output_dict=True,
                                   zero_division=0)
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "macro_f1": round(f1_score(y_true, y_pred, labels=labels, average="macro",
                                   zero_division=0), 4),
        "per_class": {label: {k: round(report[label][k], 4)
                              for k in ("precision", "recall", "f1-score", "support")}
                      for label in labels},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def load_test_set(config: dict[str, Any]):
    d = config["data"]
    df = load_tweets(d["csv_path"], d["timezone"])
    return time_split(df, d["train_end"], d["val_day"], d["test_start"])["test"]


def plot_confusion(results: dict[str, dict], path: Path) -> None:
    fig, axes = plt.subplots(1, len(results), figsize=(4.2 * len(results), 4))
    for ax, (name, res) in zip(axes, results.items()):
        cm = res["confusion_matrix"]
        threshold = max(map(max, cm)) / 2
        ax.imshow(cm, cmap="Blues")
        for i in range(len(LABELS)):
            for j in range(len(LABELS)):
                ax.text(j, i, cm[i][j], ha="center", va="center",
                        color="white" if cm[i][j] > threshold else "black")
        ax.set_xticks(range(len(LABELS)), LABELS)
        ax.set_yticks(range(len(LABELS)), LABELS)
        ax.set_xlabel("predicted")
        ax.set_title(f"{name}\naccuracy {res['accuracy']:.3f} | macro-F1 {res['macro_f1']:.3f}",
                     fontsize=10)
    axes[0].set_ylabel("human label")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def evaluate(config: dict[str, Any], model_dir: str | Path, reports_dir: str | Path = "reports",
             include_original: bool = True) -> dict[str, dict]:
    """Score all models on the test split and write the reports."""
    test = load_test_set(config)
    texts, y_true = test["clean_text"].tolist(), test["airline_sentiment"].tolist()
    max_len = config["model"]["max_length"]

    results = {"baseline (always negative)": score(y_true, ["negative"] * len(y_true))}
    if include_original:
        original = SentimentModel(config["model"]["base"], max_length=max_len)
        original_preds = original.predict(texts, clean=False)
        results["original"] = score(y_true, [label for label, _ in original_preds])
        del original
    preds = SentimentModel(model_dir, max_length=max_len).predict(texts, clean=False)
    results["fine-tuned"] = score(y_true, [label for label, _ in preds])

    reports = Path(reports_dir)
    reports.mkdir(parents=True, exist_ok=True)
    summary = {"model_dir": str(model_dir), "test_tweets": len(test),
               "test_days": f"{config['data']['test_start']} onwards", "results": results}
    (reports / "evaluation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    rows = [f"| {name} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} | "
            + " | ".join(f"{r['per_class'][label]['recall']:.2f}" for label in LABELS) + " |"
            for name, r in results.items()]
    (reports / "evaluation.md").write_text(
        f"Test set: {len(test)} tweets from {config['data']['test_start']} onwards "
        "(never seen in training).\n\n"
        "| Model | Accuracy | Macro-F1 | Recall neg | Recall neu | Recall pos |\n"
        "|---|---|---|---|---|---|\n" + "\n".join(rows) + "\n", encoding="utf-8")

    plot_confusion(results, reports / "confusion_matrices.png")

    errors = test.assign(predicted=[label for label, _ in preds],
                         confidence=[conf for _, conf in preds])
    errors = errors[errors["predicted"] != errors["airline_sentiment"]]
    errors.sort_values("confidence", ascending=False)[
        ["tweet_id", "airline", "airline_sentiment", "predicted", "confidence", "text"]
    ].to_csv(reports / "errors.csv", index=False)

    for name, r in results.items():
        print(f"{name:28} accuracy {r['accuracy']:.3f} | macro-F1 {r['macro_f1']:.3f}")
    print(f"\nReports written to {reports}/")
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate models on the test days.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--model", help="fine-tuned model directory (default: train.output_dir)")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--skip-original", action="store_true",
                        help="do not score the base model")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    evaluate(config, args.model or config["train"]["output_dir"], args.reports_dir,
             include_original=not args.skip_original)


if __name__ == "__main__":
    main()
