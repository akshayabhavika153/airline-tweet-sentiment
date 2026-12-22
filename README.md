# Airline Tweet Sentiment

[![tests](https://github.com/akshayabhavika153/airline-tweet-sentiment/actions/workflows/tests.yml/badge.svg)](https://github.com/akshayabhavika153/airline-tweet-sentiment/actions/workflows/tests.yml)

This project fine-tunes RoBERTa to classify tweets aimed at US airlines as **negative**, **neutral** or **positive**. It also replays the tweets in their original order, as if they were arriving live, and raises an alert when negative sentiment spikes.

The training data comes from earlier days and the test data from later days, so the evaluation mirrors how the model would be used in production: trained on the past, run on the future.

## Results

The test set is **4,559 tweets from 23–24 February 2015**. None of them were used for training or model selection.

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Always "negative" (baseline) | 0.635 | 0.259 |
| `twitter-roberta-base-sentiment-latest` (pre-trained) | 0.756 | 0.717 |
| **Fine-tuned (this project)** | **0.841** | **0.785** |

To check the result wasn't luck, the model was retrained with three other random seeds:

| Seed | Test accuracy | Test macro-F1 |
|---|---|---|
| 1 | 0.849 | 0.802 |
| 2 | 0.850 | 0.808 |
| 3 | 0.848 | 0.799 |
| **mean ± sd** | **0.849 ± 0.001** | **0.803 ± 0.004** |

Every seed beats the pre-trained model by at least 0.08 macro-F1.

![Confusion matrices](reports/confusion_matrices.png)

**What fine-tuning changed**
- **Complaints are no longer missed.** The pre-trained model labelled 548 negative test tweets as neutral; the fine-tuned model labels only 136. These are mostly complaints phrased as questions, such as *"what is the holdup? Should I be looking for another flight?"*. Negative recall rises from 0.77 to 0.93.
- **Trade-off on neutral tweets.** The fine-tuned model leans slightly towards negative: neutral recall falls from 0.65 to 0.59.
- **Training settings.** The best checkpoint was chosen by validation macro-F1 (0.825, at epoch 2). Validation loss is lowest after the first epoch, so training longer leads to overfitting. Training takes about 2.5 minutes on a T4 GPU.

### Chronological replay and alerts

![United timeline, fine-tuned model](reports/stream_united.png)

The 3,822 United tweets are replayed with their original gaps between tweets, sped up 10,000×. Each 3-hour window is compared with the running average of all earlier windows. It is flagged when:
- its share of negative tweets is at least 15 percentage points above that average, and
- it contains at least 15 tweets.

| Model | Alerts | Overall negative share |
|---|---|---|
| Pre-trained | 18 Feb 00:00, 22 Feb 03:00, 23 Feb 00:00 | 0.56 |
| Fine-tuned | 22 Feb 03:00 | 0.70 |
| Human labels (for reference) | 18 Feb 00:00, 22 Feb 03:00, 23 Feb 00:00 | 0.69 |

The pre-trained model under-counts negative tweets by a roughly constant amount. Because the rule compares each window with the model's own running average, that bias cancels out, and it flags the same three windows as the human labels.

The fine-tuned model's negative share is close to the human level. Because its running average is already high, a jump of 15 points is harder to reach, and two of the spikes stay under the threshold.

So a better classifier needs its alert threshold re-tuned: the threshold depends on the model. Only 23–24 Feb is unseen data for the fine-tuned model, so the comparison on earlier days is indicative only.

**Latency:** on a T4 GPU, without the live chart, the median latency from a tweet's arrival to its prediction is 13 ms (95th percentile 36 ms). This was measured on the pre-trained model's replay; the fine-tuned model has the same architecture. When several tweets are waiting, they are classified in one batch. In the exploration notebook, this raised throughput from about 100 tweets/s to between 470 and 1,330 tweets/s, depending on the Colab GPU allocated.

## How it works

```
Tweets.csv ─► load + clean ─► chronological split ─► fine-tune ─► evaluate on test days
                                                                 └► replay in time order ─► alerts
                                                                 └► interactive demo
```

- **Preprocessing:** mentions become `@user` and URLs become `http`, the format the base model was pre-trained on. Emojis, punctuation and negations are kept. Training and inference use the same function.
- **Leakage control:** the split is by date (train 17–21 Feb, validation 22 Feb, test 23–24 Feb). Test tweets whose text also appears in the training or validation data are removed.
- **Reproducibility:** every setting lives in `config.yaml`. Each training run saves its metrics, the configuration it used, and its library versions next to the model.
- **Dynamic batching:** the stream classifies everything already queued, up to 32 tweets, in one forward pass. Latency is measured from each tweet's arrival, so time spent waiting in the queue is included.
- **Alerts:** each window is compared only with earlier windows, and the newest window is skipped until it is complete. Results therefore match what a live system would have produced.

## Getting started

Requires Python 3.10+. A GPU is recommended for training; inference and the tests run on a CPU.

```bash
git clone https://github.com/akshayabhavika153/airline-tweet-sentiment.git
cd airline-tweet-sentiment
pip install -e ".[dev,app]"
```

Download `Tweets.csv` from [Kaggle](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment) into `data/`. See [data/README.md](data/README.md).

To run everything on a free Colab GPU instead, use [notebooks/colab_quickstart.ipynb](notebooks/colab_quickstart.ipynb).

## Usage

```bash
tweet-sentiment train                       # fine-tune, saves models/airline_roberta/
tweet-sentiment evaluate                    # test-set report in reports/
tweet-sentiment seeds --seeds 1 2 3         # variance across random seeds
tweet-sentiment stream --airline United     # chronological replay with alerts
tweet-sentiment predict "@united my bag is lost again"
tweet-sentiment app --compare-original      # interactive demo (add --share for a public link)
```

Each command accepts `--config` (default `config.yaml`). Run `tweet-sentiment <command> --help` for all options.

The demo shows predictions while you type, with the pre-trained and fine-tuned models side by side. Submitted comments are added to a feed with a running sentiment distribution.

## Project structure

```
├── config.yaml                 # data split, model and training settings
├── src/tweet_sentiment/
│   ├── preprocess.py           # tweet normalisation
│   ├── data.py                 # loading and chronological split
│   ├── train.py                # fine-tuning
│   ├── predict.py              # batched inference
│   ├── evaluate.py             # test-set evaluation and reports
│   ├── seeds.py                # multi-seed experiments
│   ├── stream.py               # chronological replay, dynamic batching, alerts
│   ├── app.py                  # Gradio demo
│   └── cli.py                  # tweet-sentiment command
├── tests/                      # pytest suite, runs on CPU with a tiny local model
├── notebooks/
│   ├── exploration.ipynb       # analysis behind the design decisions
│   └── colab_quickstart.ipynb
└── reports/                    # results from the runs reported above
```

## Testing

```bash
pytest
ruff check src tests
```

The tests build a tiny, randomly initialised model locally, so they need no network access or GPU. A fake clock is used to test the streaming logic. GitHub Actions runs the linter and the tests on every push.

## Limitations

- The dataset covers one week in February 2015 and six US airlines. Behaviour on other periods or domains is untested.
- Human labels contain noise. Some tweets labelled positive are clearly negative, which limits the accuracy any model can reach.
- Sarcasm is only partly handled.
- The alert rule uses a fixed threshold. A per-model threshold, or a statistical test such as a z-score on the window count, would be more robust.
- Reading live tweets from the X API requires a paid plan, so the stream replays recorded tweets instead.

## Acknowledgements

- Dataset: [Twitter US Airline Sentiment](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment) (CrowdFlower / Figure Eight).
- Base model: [cardiffnlp/twitter-roberta-base-sentiment-latest](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) (Loureiro et al., 2022).

## License

Code is released under the [MIT License](LICENSE). The dataset and base model are subject to their own licences.
