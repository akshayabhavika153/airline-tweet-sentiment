"""Interactive Gradio demo.

Usage:
    tweet-sentiment app [--model DIR] [--compare-original] [--share]

Predictions update while typing; submitted comments are added to a feed with a
running sentiment distribution.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from . import LABELS
from .config import load_config
from .predict import SentimentModel

ORIGINAL = "original"
FINETUNED = "fine-tuned"
EXAMPLES = [
    "@united what is the holdup? Should I be looking for another flight?",
    "@united great, another 3 hour delay. thanks a lot",
    "@delta what time does boarding start?",
    "@SouthwestAir the crew was amazing, thank you!",
]


def classify(models: dict[str, SentimentModel], text: str) -> dict[str, dict[str, float]]:
    """Label probabilities from each model; empty for blank input."""
    if not text or not text.strip():
        return {}
    return {name: model.predict_proba([text])[0] for name, model in models.items()}


def add_to_feed(models: dict[str, SentimentModel], text: str,
                feed: list[dict[str, Any]]) -> list[dict[str, Any]]:
    results = classify(models, text)
    if not results:
        return feed
    row: dict[str, Any] = {"comment": text.strip()}
    for name, probs in results.items():
        label = max(probs, key=probs.get)
        row[f"{name} sentiment"] = label
        row[f"{name} confidence"] = round(probs[label], 2)
    return feed + [row]


def feed_table(feed: list[dict[str, Any]]) -> pd.DataFrame:
    """Feed as a table, newest first."""
    return pd.DataFrame(feed[::-1]) if feed else pd.DataFrame(columns=["comment"])


def mood_summary(feed: list[dict[str, Any]], model_name: str) -> pd.DataFrame:
    column = f"{model_name} sentiment"
    labels = [row[column] for row in feed if column in row]
    total = max(len(labels), 1)
    return pd.DataFrame({"sentiment": list(LABELS),
                         "share (%)": [round(100 * labels.count(label) / total, 1)
                                       for label in LABELS]})


def build_app(models: dict[str, SentimentModel]):
    import gradio as gr

    main_name = FINETUNED if FINETUNED in models else next(iter(models))

    def on_type(text):
        results = classify(models, text)
        return [results.get(name, {}) for name in models]

    def on_submit(text, feed):
        feed = add_to_feed(models, text, feed)
        n = len(feed)
        summary = f"**{n} comment{'s' if n != 1 else ''} so far**" if n else ""
        return ("", feed, feed_table(feed), mood_summary(feed, main_name), summary,
                *[{} for _ in models])

    with gr.Blocks(title="Airline tweet sentiment") as demo:
        gr.Markdown(
            "# Airline tweet sentiment\n"
            "Type a comment addressed to an airline. The prediction updates as you type; "
            "press **Enter** to add it to the feed."
        )
        feed = gr.State([])
        text = gr.Textbox(label="Comment", lines=1, max_lines=1, autofocus=True,
                          placeholder="@united my flight is delayed again")
        with gr.Row():
            labels = [gr.Label(label=f"{name} model", num_top_classes=3) for name in models]
        with gr.Row():
            add = gr.Button("Add to feed", variant="primary")
            clear = gr.Button("Clear feed")
        gr.Examples(examples=EXAMPLES, inputs=text)
        summary = gr.Markdown()
        chart = gr.BarPlot(mood_summary([], main_name), x="sentiment", y="share (%)",
                           title=f"Feed sentiment ({main_name} model)", y_lim=[0, 100],
                           height=260)
        table = gr.Dataframe(feed_table([]), label="Feed (newest first)", wrap=True)

        text.change(on_type, inputs=text, outputs=labels, show_progress="hidden")
        outputs = [text, feed, table, chart, summary, *labels]
        text.submit(on_submit, inputs=[text, feed], outputs=outputs)
        add.click(on_submit, inputs=[text, feed], outputs=outputs)
        clear.click(lambda: ([], feed_table([]), mood_summary([], main_name), ""),
                    outputs=[feed, table, chart, summary])
    return demo


def load_models(config: dict[str, Any], model_dir: str | Path,
                compare_original: bool = False) -> dict[str, SentimentModel]:
    max_len = config["model"]["max_length"]
    models = {}
    if compare_original:
        models[ORIGINAL] = SentimentModel(config["model"]["base"], max_length=max_len)
    models[FINETUNED] = SentimentModel(model_dir, max_length=max_len)
    return models


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Interactive sentiment demo.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--model", help="model directory (default: train.output_dir)")
    parser.add_argument("--compare-original", action="store_true",
                        help="also show the base model's prediction")
    parser.add_argument("--share", action="store_true", help="create a public Gradio link")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    models = load_models(config, args.model or config["train"]["output_dir"],
                         args.compare_original)
    build_app(models).launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
