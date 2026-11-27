"""Train a TF-IDF + feedforward neural network for IMDB sentiment analysis."""
import json
import os
import pickle
import re

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

DATA_PATH = "data/imdb_top_500.csv"
MODEL_DIR = "model"
os.makedirs(MODEL_DIR, exist_ok=True)

MAX_FEATURES = 5000
HIDDEN_DIM = 128
EPOCHS = 30
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
TEST_SIZE = 0.2
RANDOM_SEED = 42

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


def clean_text(text: str) -> str:
    """Remove HTML tags, non-letter characters and lowercase the text."""
    text = str(text)
    text = re.sub(r"<[^>]+>", " ", text)  # strip HTML like <br />
    text = re.sub(r"[^a-z\s]", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


class SentimentNN(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(1)


def main():
    df = pd.read_csv(DATA_PATH)
    df["clean"] = df["text"].apply(clean_text)
    X = df["clean"].values
    y = df["label"].values.astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )

    vectorizer = TfidfVectorizer(max_features=MAX_FEATURES, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train).toarray()
    X_test_vec = vectorizer.transform(X_test).toarray()

    input_dim = X_train_vec.shape[1]
    print(f"Train size: {len(X_train)}, Test size: {len(X_test)}, Vocab dim: {input_dim}")

    model = SentimentNN(input_dim, HIDDEN_DIM)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    X_train_t = torch.tensor(X_train_vec, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32)

    n = len(X_train_t)
    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(n)
        total_loss = 0.0
        for i in range(0, n, BATCH_SIZE):
            idx = perm[i : i + BATCH_SIZE]
            optimizer.zero_grad()
            logits = model(X_train_t[idx])
            loss = criterion(logits, y_train_t[idx])
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(idx)
        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch + 1}/{EPOCHS}, loss={total_loss / n:.4f}")

    model.eval()
    X_test_t = torch.tensor(X_test_vec, dtype=torch.float32)
    with torch.no_grad():
        probs = torch.sigmoid(model(X_test_t)).numpy()
    preds = (probs >= 0.5).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y_test, preds)),
        "f1": float(f1_score(y_test, preds)),
        "precision": float(precision_score(y_test, preds)),
        "recall": float(recall_score(y_test, preds)),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "vocab_dim": int(input_dim),
    }
    print("Test metrics:", json.dumps(metrics, indent=2))

    torch.save(model.state_dict(), os.path.join(MODEL_DIR, "model.pt"))
    with open(os.path.join(MODEL_DIR, "vectorizer.pkl"), "wb") as f:
        pickle.dump(vectorizer, f)

    config = {
        "model": "tfidf-feedforward-nn",
        "max_features": MAX_FEATURES,
        "ngram_range": [1, 2],
        "hidden_dim": HIDDEN_DIM,
        "input_dim": int(input_dim),
        "threshold": 0.5,
    }
    with open(os.path.join(MODEL_DIR, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("Saved artifacts to model/: model.pt, vectorizer.pkl, config.json, metrics.json")


if __name__ == "__main__":
    main()
