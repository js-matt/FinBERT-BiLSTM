"""
Sentiment analysis module using FinBERT.

This module provides functionality to analyze financial news text
using the FinBERT model and produce sentiment scores in [-1, 1].
It can be used to replace synthetic sentiment data with real sentiment
when news data is available.
"""

import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from config import FINBERT_MODEL, DEVICE


class FinBERTSentimentAnalyzer:
    """Analyze financial text sentiment using FinBERT."""

    def __init__(self, model_name: str = FINBERT_MODEL):
        self.device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
        print(f"Loading FinBERT model on {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        # FinBERT labels: positive, negative, neutral
        self.label_map = {0: 1.0, 1: -1.0, 2: 0.0}  # positive, negative, neutral

    def analyze(self, text: str) -> float:
        """
        Analyze a single text and return sentiment score in [-1, 1].

        Args:
            text: Financial news text to analyze.

        Returns:
            Sentiment score: positive (>0), negative (<0), neutral (~0).
        """
        inputs = self.tokenizer(
            text, return_tensors="pt", truncation=True, max_length=512, padding=True
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()[0]

        # Weighted score: positive_prob * 1 + negative_prob * (-1) + neutral_prob * 0
        score = float(probs[0] * 1.0 + probs[1] * (-1.0) + probs[2] * 0.0)
        return np.clip(score, -1.0, 1.0)

    def analyze_batch(self, texts: list[str]) -> list[float]:
        """Analyze a batch of texts."""
        scores = []
        for text in texts:
            scores.append(self.analyze(text))
        return scores


def demo():
    """Demo sentiment analysis on sample financial texts."""
    analyzer = FinBERTSentimentAnalyzer()

    sample_texts = [
        "Bitcoin surges to new all-time high as institutional adoption grows",
        "Cryptocurrency market crashes amid regulatory crackdown fears",
        "Ethereum network completes major upgrade successfully",
        "Crypto trading volume remains stable with mixed signals",
        "SEC announces new investigation into cryptocurrency exchanges",
    ]

    print("\nFinBERT Sentiment Analysis Demo:")
    print("=" * 70)
    for text in sample_texts:
        score = analyzer.analyze(text)
        label = "Positive" if score > 0.1 else ("Negative" if score < -0.1 else "Neutral")
        print(f"Score: {score:+.4f} [{label:>8}]  {text}")


if __name__ == "__main__":
    demo()
