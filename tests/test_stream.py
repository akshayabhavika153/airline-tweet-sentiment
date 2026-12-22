import json

import pandas as pd
import pytest
import yaml

pytest.importorskip("torch")
pytest.importorskip("transformers")

from tweet_sentiment.cli import main as cli_main  # noqa: E402
from tweet_sentiment.stream import find_alerts, run_stream, stream_in_time  # noqa: E402
from tweet_sentiment.train import train  # noqa: E402


def make_records(windows):
    """Records with (n_negative, n_neutral) tweets per consecutive 3-hour window."""
    start = pd.Timestamp("2015-02-17 00:30", tz="America/New_York")
    rows = []
    for w, (neg, other) in enumerate(windows):
        t = start + pd.Timedelta(hours=3 * w)
        rows += [(t, "negative")] * neg + [(t, "neutral")] * other
    return pd.DataFrame(rows, columns=["created", "label"])


def test_alert_raised_on_spike():
    alerts = find_alerts(make_records([(10, 10), (10, 10), (10, 10), (18, 2), (1, 0)]))
    assert len(alerts) == 1
    assert alerts["negative_share"].iloc[0] == 0.9


def test_small_windows_do_not_alert():
    assert find_alerts(make_records([(10, 10), (10, 10), (5, 0), (1, 0)])).empty


def test_incomplete_window_is_ignored():
    assert find_alerts(make_records([(10, 10), (10, 10), (20, 0)])).empty


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds


class SlowModel:
    """Takes 0.5 s per batch on the fake clock."""

    def __init__(self, clock):
        self.clock, self.batches = clock, []

    def predict(self, texts, batch_size=32, clean=False):
        self.clock.t += 0.5
        self.batches.append(len(texts))
        return [("negative", 0.9)] * len(texts)


def test_dynamic_batching_and_latency():
    created = pd.to_datetime(["2015-02-17 10:00:00.0", "2015-02-17 10:00:00.1",
                              "2015-02-17 10:00:00.2", "2015-02-17 10:00:05.0"]).tz_localize("UTC")
    data = pd.DataFrame({"created": created, "clean_text": ["a", "b", "c", "d"]})
    clock = FakeClock()
    model = SlowModel(clock)
    out = list(stream_in_time(data, model, speedup=1, clock=clock, sleep=clock.sleep))
    assert model.batches == [1, 2, 1]
    latencies = [lat for _, _, lats in out for lat in lats]
    assert latencies[0] == pytest.approx(500)
    assert latencies[1] == pytest.approx(900)


def test_run_stream_writes_reports(tiny_config, tmp_path):
    records, _, summary = run_stream(tiny_config, train(tiny_config), airline="united",
                                     speedup=1e7, reports_dir=tmp_path)
    assert len(records) == summary["tweets"] == 20
    assert (tmp_path / "stream_united.png").exists()
    saved = json.loads((tmp_path / "stream_united.json").read_text())
    assert set(saved["latency_ms"]) == {"p50", "p95", "max"}


def test_unknown_airline_raises(tiny_config, tmp_path):
    with pytest.raises(ValueError, match="Choose from"):
        run_stream(tiny_config, train(tiny_config), airline="Ryanair", reports_dir=tmp_path)


def test_cli_help(capsys):
    assert cli_main(["--help"]) == 0
    assert "Commands:" in capsys.readouterr().out
    assert cli_main(["unknown"]) == 2


def test_cli_predict(tiny_config, tmp_path, capsys):
    cfg = tmp_path / "config.yaml"
    cfg.write_text(yaml.safe_dump(tiny_config))
    cli_main(["predict", "@united my bag is lost", "--config", str(cfg),
              "--model", str(train(tiny_config))])
    assert "my bag is lost" in capsys.readouterr().out
