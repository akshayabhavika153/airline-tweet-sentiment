"""Replay tweets in chronological order with spike alerts.

Usage:
    tweet-sentiment stream --airline United [--speedup 10000]

Tweets are replayed with their original inter-arrival times, compressed by
``speedup``. Tweets that arrive while the model is busy are classified together
(dynamic batching). Writes ``stream_<airline>.png`` and ``stream_<airline>.json``.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import LABELS  # noqa: E402
from .config import load_config  # noqa: E402
from .data import load_tweets  # noqa: E402
from .predict import SentimentModel  # noqa: E402

COLORS = {"negative": "#d1495b", "neutral": "#8d99ae", "positive": "#2a9d8f"}


def stream_in_time(data: pd.DataFrame, model, speedup: float = 10000, max_batch: int = 32,
                   clock: Callable[[], float] = time.monotonic,
                   sleep: Callable[[float], None] = time.sleep) -> Iterator[tuple]:
    """Yield ``(rows, predictions, latencies_ms)`` for each batch.

    ``data`` must be sorted by ``created``. Latency is measured from each
    tweet's arrival time, so queueing delay is included.
    """
    offsets = (data["created"] - data["created"].iloc[0]).dt.total_seconds().to_numpy() / speedup
    texts = data["clean_text"].tolist()
    start = clock()
    i, n = 0, len(data)
    while i < n:
        now = clock() - start
        arrived = int(np.searchsorted(offsets, now, side="right"))
        if arrived <= i:
            sleep(offsets[i] - now)
            continue
        j = min(arrived, i + max_batch)
        preds = model.predict(texts[i:j], batch_size=j - i, clean=False)
        done = clock() - start
        yield data.iloc[i:j], preds, [(done - offsets[k]) * 1000 for k in range(i, j)]
        i = j


def bucket_counts(records: pd.DataFrame, bucket: str = "3h") -> pd.DataFrame:
    """Number of tweets per label in each time window."""
    windows = records["created"].dt.floor(bucket)
    return pd.crosstab(windows, records["label"]).reindex(columns=list(LABELS), fill_value=0)


def find_alerts(records: pd.DataFrame, bucket: str = "3h", min_tweets: int = 15,
                jump: float = 0.15) -> pd.DataFrame:
    """Windows whose negative share exceeds the running average of earlier windows by ``jump``.

    Only past windows form the baseline, and the most recent window is excluded
    because it is still incomplete.
    """
    counts = bucket_counts(records, bucket).iloc[:-1]
    total = counts.sum(axis=1)
    neg_share = counts["negative"] / total
    normal = (counts["negative"].cumsum() / total.cumsum()).shift(1)
    is_alert = (total >= min_tweets) & (neg_share > normal + jump)
    return pd.DataFrame({"tweets": total, "negative_share": neg_share.round(3),
                         "normal": normal.round(3)})[is_alert]


def draw_timeline(records: pd.DataFrame, title: str, bucket: str = "3h",
                  alert_cfg: dict[str, Any] | None = None):
    """Sentiment share and tweet volume per window, with alert windows shaded."""
    counts = bucket_counts(records, bucket)
    share = counts.div(counts.sum(axis=1), axis=0) * 100
    alerts = find_alerts(records, bucket, **(alert_cfg or {}))
    step = pd.Timedelta(bucket)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True, height_ratios=[2, 1])
    for t in alerts.index:
        ax1.axvspan(t, t + step, color="red", alpha=0.15)
    for label in LABELS:
        ax1.plot(share.index + step / 2, share[label], color=COLORS[label], lw=2,
                 label=f"{label} ({counts[label].sum()})")
    ax1.set_ylabel("% of tweets")
    ax1.set_ylim(0, 100)
    ax1.legend(loc="upper left")
    ax1.grid(alpha=0.3)

    bottom = np.zeros(len(counts))
    for label in LABELS:
        ax2.bar(counts.index, counts[label], bottom=bottom,
                width=step / pd.Timedelta("1D") * 0.9, align="edge", color=COLORS[label])
        bottom += counts[label].values
    ax2.set_ylabel(f"tweets / {bucket}")
    ax2.set_xlabel(f"tweet time ({records['created'].dt.tz})")
    fig.suptitle(f"{title}  |  {len(alerts)} alert(s)")
    fig.autofmt_xdate()
    return fig, alerts


def run_stream(config: dict[str, Any], model_dir: str | Path, airline: str = "United",
               speedup: float = 10000, max_batch: int = 32, reports_dir: str | Path = "reports",
               on_update: Callable[[pd.DataFrame], None] | None = None,
               update_every: float = 1.0):
    """Replay one airline's tweets through the model and write the reports.

    ``on_update`` is called with the records so far roughly every
    ``update_every`` seconds, e.g. to redraw a chart in a notebook.
    """
    d = config["data"]
    df = load_tweets(d["csv_path"], d["timezone"])
    tweets = df[df["airline"].str.lower() == airline.lower()].sort_values("created")
    if tweets.empty:
        raise ValueError(f"No tweets for airline {airline!r}. "
                         f"Choose from: {sorted(df['airline'].unique())}")
    model = SentimentModel(model_dir, max_length=config["model"]["max_length"])

    rows, latencies, sizes = [], [], []
    started = last = time.monotonic()
    for batch, preds, lat in stream_in_time(tweets, model, speedup, max_batch):
        rows += [(c, label, conf) for c, (label, conf) in zip(batch["created"], preds)]
        latencies += lat
        sizes.append(len(batch))
        if on_update and time.monotonic() - last >= update_every:
            on_update(pd.DataFrame(rows, columns=["created", "label", "confidence"]))
            last = time.monotonic()
    elapsed = time.monotonic() - started
    records = pd.DataFrame(rows, columns=["created", "label", "confidence"])

    reports = Path(reports_dir)
    reports.mkdir(parents=True, exist_ok=True)
    slug = airline.lower().replace(" ", "_")
    fig, alerts = draw_timeline(records, f"{airline}: {len(records)} tweets, model {model_dir}")
    fig.savefig(reports / f"stream_{slug}.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "airline": airline,
        "model": str(model_dir),
        "tweets": len(records),
        "speedup": speedup,
        "elapsed_s": round(elapsed, 1),
        "throughput_per_s": round(len(records) / elapsed, 1),
        "latency_ms": {"p50": round(float(np.percentile(latencies, 50)), 1),
                       "p95": round(float(np.percentile(latencies, 95)), 1),
                       "max": round(float(max(latencies)), 1)},
        "batch_size": {"mean": round(float(np.mean(sizes)), 2), "max": int(max(sizes))},
        "negative_share": round(float((records["label"] == "negative").mean()), 3),
        "alerts": [{"window_start": t.isoformat(), "tweets": int(row["tweets"]),
                    "negative_share": float(row["negative_share"]),
                    "normal": float(row["normal"])}
                   for t, row in alerts.iterrows()],
    }
    (reports / f"stream_{slug}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lat = summary["latency_ms"]
    print(f"{airline}: {len(records)} tweets in {summary['elapsed_s']}s | "
          f"latency p50 {lat['p50']} ms, p95 {lat['p95']} ms | {len(alerts)} alert(s)")
    for a in summary["alerts"]:
        print(f"  ALERT {a['window_start']}: negative {a['negative_share']:.0%} "
              f"(normal {a['normal']:.0%}, {a['tweets']} tweets)")
    return records, alerts, summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Replay tweets chronologically with alerts.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--model", help="model directory (default: train.output_dir)")
    parser.add_argument("--airline", default="United")
    parser.add_argument("--speedup", type=float, default=10000)
    parser.add_argument("--reports-dir", default="reports")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    run_stream(config, args.model or config["train"]["output_dir"], args.airline,
               args.speedup, reports_dir=args.reports_dir)


if __name__ == "__main__":
    main()
