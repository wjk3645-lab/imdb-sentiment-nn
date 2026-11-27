"""Load the trained model and predict sentiment of input texts."""
import json
import os
import pickle
import re

import torch
import torch.nn as nn

MODEL_DIR = "model"


def clean_text(text: str) -> str:
    text = str(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


class SentimentNN(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(1)


def load_artifacts():
    with open(os.path.join(MODEL_DIR, "config.json")) as f:
        config = json.load(f)
    with open(os.path.join(MODEL_DIR, "vectorizer.pkl"), "rb") as f:
        vectorizer = pickle.load(f)
    model = SentimentNN(config["input_dim"], config["hidden_dim"])
    model.load_state_dict(torch.load(os.path.join(MODEL_DIR, "model.pt"), map_location="cpu"))
    model.eval()
    return model, vectorizer, config


def predict(texts):
    model, vectorizer, config = load_artifacts()
    cleaned = [clean_text(t) for t in texts]
    X = vectorizer.transform(cleaned).toarray()
    X_t = torch.tensor(X, dtype=torch.float32)
    with torch.no_grad():
        probs = torch.sigmoid(model(X_t)).numpy()
    preds = (probs >= config["threshold"]).astype(int)
    return [
        {
            "text": t,
            "label": int(p),
            "sentiment": "positive" if p == 1 else "negative",
            "score": float(s),
        }
        for t, p, s in zip(texts, preds, probs)
    ]


if __name__ == "__main__":
    import sys

    samples = sys.argv[1:] or [
        "This movie was fantastic and exciting",
        "This movie was terrible and boring",
    ]
    for r in predict(samples):
        print(r)
