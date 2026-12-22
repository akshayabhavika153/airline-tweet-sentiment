"""Command-line entry point.

Usage: tweet-sentiment <command> [options]

Commands:
  train      fine-tune the model
  evaluate   score models on the test days
  seeds      repeat training with several seeds
  stream     replay tweets chronologically with alerts
  predict    classify text from the command line
  app        launch the interactive demo
"""

from __future__ import annotations

import argparse
import sys

from . import evaluate, seeds, stream, train


def predict_main(argv: list[str] | None = None) -> None:
    from .config import load_config
    from .predict import SentimentModel

    parser = argparse.ArgumentParser(prog="tweet-sentiment predict",
                                     description="Classify text from the command line.")
    parser.add_argument("texts", nargs="+")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--model", help="model directory (default: train.output_dir)")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    model = SentimentModel(args.model or config["train"]["output_dir"],
                           max_length=config["model"]["max_length"])
    for text, (label, conf) in zip(args.texts, model.predict(args.texts)):
        print(f"{label:>8}  {conf:.2f}  {text}")


def app_main(argv: list[str] | None = None) -> None:
    from . import app  # gradio is an optional dependency

    app.main(argv)


COMMANDS = {
    "train": train.main,
    "evaluate": evaluate.main,
    "seeds": seeds.main,
    "stream": stream.main,
    "predict": predict_main,
    "app": app_main,
}


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in ("-h", "--help"):
        print(__doc__.strip())
        return 0
    if not argv or argv[0] not in COMMANDS:
        print(__doc__.strip())
        return 2
    COMMANDS[argv[0]](argv[1:])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
