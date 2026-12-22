Test set: 4559 tweets from 2015-02-23 onwards (never seen in training).

| Model | Accuracy | Macro-F1 | Recall neg | Recall neu | Recall pos |
|---|---|---|---|---|---|
| baseline (always negative) | 0.635 | 0.259 | 1.00 | 0.00 | 0.00 |
| original | 0.756 | 0.717 | 0.77 | 0.65 | 0.88 |
| fine-tuned | 0.841 | 0.785 | 0.93 | 0.59 | 0.84 |
