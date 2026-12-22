"""Batched inference with a saved or Hugging Face Hub model."""

from __future__ import annotations

from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .preprocess import clean_tweet


class SentimentModel:
    """Sequence-classification model that maps tweets to sentiment labels."""

    def __init__(self, name_or_path: str | Path, max_length: int = 64,
                 device: str | None = None):
        self.name = str(name_or_path)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(name_or_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(name_or_path)
        self.model.to(self.device).eval()
        self.id2label = {int(i): label for i, label in self.model.config.id2label.items()}

    def _probs(self, texts: list[str]) -> torch.Tensor:
        enc = self.tokenizer(texts, padding=True, truncation=True,
                             max_length=self.max_length, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            return torch.softmax(self.model(**enc).logits, dim=-1)

    def predict_proba(self, texts: list[str], clean: bool = True) -> list[dict[str, float]]:
        """Probability of every label for each text."""
        texts = [clean_tweet(t) for t in texts] if clean else list(texts)
        return [{self.id2label[i]: round(p, 4) for i, p in enumerate(row)}
                for row in self._probs(texts).tolist()]

    def predict(self, texts: list[str], batch_size: int = 64,
                clean: bool = True) -> list[tuple[str, float]]:
        """Predicted label and its probability for each text."""
        texts = [clean_tweet(t) for t in texts] if clean else list(texts)
        results = []
        for start in range(0, len(texts), batch_size):
            conf, idx = self._probs(texts[start:start + batch_size]).max(dim=-1)
            results += [(self.id2label[int(i)], round(float(c), 4))
                        for i, c in zip(idx.tolist(), conf.tolist())]
        return results
