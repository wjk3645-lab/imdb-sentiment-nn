# IMDB Sentiment Analysis — Neural Network + CI/CD to Hugging Face

A complete machine-learning engineering project: a **TF-IDF + feedforward neural network**
that classifies IMDB movie reviews as positive or negative, with a fully automated
**GitHub Actions → Hugging Face Hub** deployment pipeline.

## What it does

1. `train.py` loads `data/imdb_top_500.csv`, preprocesses the reviews, vectorizes them with
   TF-IDF, and trains a small feedforward neural network (PyTorch).
2. It saves the trained artifacts:
   - `model/model.pt` — model weights
   - `model/vectorizer.pkl` — TF-IDF vectorizer
   - `model/config.json` — model configuration
   - `model/metrics.json` — evaluation metrics
3. `predict.py` loads the artifacts and predicts the sentiment of new reviews.

On every push to `main`, GitHub Actions automatically trains the model and uploads the
artifacts to a Hugging Face model repository — no manual uploads.

## Project structure

```
imdb-sentiment-nn/
├── data/
│   └── imdb_top_500.csv
├── model/                 (generated artifacts)
├── train.py
├── predict.py
├── requirements.txt
├── README.md
└── .github/
    └── workflows/
        └── train-and-upload.yml
```

## Dataset

- `data/imdb_top_500.csv`: 500 IMDB reviews with columns `text`, `label` (1 = positive,
  0 = negative), and `rating`.

## Run locally

```bash
pip install -r requirements.txt
python train.py
python predict.py "This movie was amazing" "I hated it"
```

## CI/CD

1. Push code to the `main` branch.
2. GitHub Actions installs dependencies, runs `train.py`, then uploads the artifacts to
   Hugging Face Hub using the `HF_TOKEN` secret.
3. The Hugging Face repo is created automatically if it does not exist.

### Required secret

In the GitHub repository, add a secret under
**Settings → Secrets and variables → Actions**:

```
HF_TOKEN = <your Hugging Face access token (write permission)>
```
