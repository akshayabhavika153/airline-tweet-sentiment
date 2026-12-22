"""Repeat training with several random seeds to measure run-to-run variance.

Usage:
    tweet-sentiment seeds --config config.yaml --seeds 1 2 3

Writes ``seeds.json`` and ``seeds.md``. Each seed's model is deleted after
scoring unless ``--keep-models`` is given.
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
from pathlib import Path
from typing import Any

from .config import load_config
from .evaluate import load_test_set, score
from .predict import SentimentModel
from .train import train


def _summarise(values: list[float]) -> dict[str, float]:
    return {"mean": round(statistics.mean(values), 4),
            "sd": round(statistics.stdev(values), 4) if len(values) > 1 else 0.0,
            "min": min(values), "max": max(values)}


def run_seeds(config: dict[str, Any], seeds: list[int], models_root: str | Path = "models/seeds",
              reports_dir: str | Path = "reports", keep: bool = False) -> dict[str, Any]:
    test = load_test_set(config)
    texts, y_true = test["clean_text"].tolist(), test["airline_sentiment"].tolist()
    runs = []
    for seed in seeds:
        print(f"\n===== seed {seed} =====")
        out = train(config, seed=seed, output_dir=Path(models_root) / f"seed_{seed}")
        model = SentimentModel(out, max_length=config["model"]["max_length"])
        result = score(y_true, [label for label, _ in model.predict(texts, clean=False)])
        val = json.loads((out / "metrics.json").read_text())["best_val"]
        runs.append({"seed": seed, "val_macro_f1": val["macro_f1"],
                     "test_accuracy": result["accuracy"], "test_macro_f1": result["macro_f1"]})
        del model
        if not keep:
            shutil.rmtree(out, ignore_errors=True)

    summary = {"seeds": list(seeds), "test_tweets": len(test), "runs": runs,
               "test_accuracy": _summarise([r["test_accuracy"] for r in runs]),
               "test_macro_f1": _summarise([r["test_macro_f1"] for r in runs])}
    reports = Path(reports_dir)
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "seeds.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    acc, f1 = summary["test_accuracy"], summary["test_macro_f1"]
    lines = ["| Seed | Val macro-F1 | Test accuracy | Test macro-F1 |", "|---|---|---|---|"]
    lines += [f"| {r['seed']} | {r['val_macro_f1']:.3f} | {r['test_accuracy']:.3f} | "
              f"{r['test_macro_f1']:.3f} |" for r in runs]
    lines.append(f"| **mean ± sd** | | **{acc['mean']:.3f} ± {acc['sd']:.3f}** | "
                 f"**{f1['mean']:.3f} ± {f1['sd']:.3f}** |")
    (reports / "seeds.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate with several seeds.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--keep-models", action="store_true")
    args = parser.parse_args(argv)
    run_seeds(load_config(args.config), args.seeds, reports_dir=args.reports_dir,
              keep=args.keep_models)


if __name__ == "__main__":
    main()
