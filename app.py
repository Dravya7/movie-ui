"""
Movie Genre Prediction - Local Backend Server
Run this with: python app.py

Requirements:
    pip install fastapi uvicorn scikit-learn nltk pandas numpy
"""

import re
import json
import csv
from pathlib import Path
import pandas as pd
import numpy as np
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.feature_extraction import text as sklearn_text
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

# ──────────────────────────────────────────────
# 1. Stopword setup
# ──────────────────────────────────────────────
try:
    nltk.data.find("corpora/stopwords")
except LookupError:

    stop_words = set(sklearn_text.ENGLISH_STOP_WORDS)
else:
    stop_words = set(stopwords.words("english"))


# ──────────────────────────────────────────────
# 2. Text helpers  (same as in the notebook)
# ──────────────────────────────────────────────
def clean_text(text: str) -> str:
    text = re.sub("'", "", text)
    text = re.sub("[^a-zA-Z]", " ", text)
    text = " ".join(text.split())
    return text.lower()


def remove_stopwords(text: str) -> str:
    return " ".join(w for w in text.split() if w not in stop_words)


# ──────────────────────────────────────────────
# 3. Load data & train model
#    Put movie.metadata.tsv and plot_summaries.txt
#    in the same folder as this script, OR update
#    the paths below.
# ──────────────────────────────────────────────
print("Loading data …")

META_PATH  = "movie.metadata.tsv"   # ← update if needed
PLOTS_PATH = "plot_summaries.txt"    # ← update if needed


def validate_dataset_file(path: str) -> None:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    # Some downloads can appear with large logical size but no actual content.
    if p.stat().st_size == 0:
        raise ValueError(f"Dataset file is empty: {path}")

    with p.open("rb") as f:
        sample = f.read(4096)
    if len(sample) == 0:
        raise ValueError(f"Dataset file has no readable bytes: {path}")

    if all(b == 0 for b in sample):
        raise ValueError(
            f"Dataset file seems corrupted/placeholder (all zero bytes): {path}. "
            "Please re-download this file."
        )


validate_dataset_file(META_PATH)
validate_dataset_file(PLOTS_PATH)

meta = pd.read_csv(META_PATH, sep="\t", header=None)
meta.columns = ["movie_id", 1, "movie_name", 3, 4, 5, 6, 7, "genre"]
meta["movie_id"] = meta["movie_id"].astype(str)

plots = []
with open(PLOTS_PATH, "r", encoding="utf-8") as f:
    reader = csv.reader(f, dialect="excel-tab")
    for row in reader:
        plots.append(row)

movie_id = [r[0] for r in plots]
plot     = [r[1] for r in plots]
movies   = pd.DataFrame({"movie_id": movie_id, "plot": plot})

movies = pd.merge(movies, meta[["movie_id", "movie_name", "genre"]], on="movie_id")

genres_list = []
for g in movies["genre"]:
    genres_list.append(list(json.loads(g).values()))
movies["genre_new"] = genres_list

movies = movies[movies["genre_new"].str.len() != 0].reset_index(drop=True)
movies["clean_plot"] = movies["plot"].apply(lambda x: remove_stopwords(clean_text(x)))

print(f"Dataset ready: {len(movies)} movies, {len(set(sum(genres_list, [])))} unique genres")

# ──────────────────────────────────────────────
# 4. Train
# ──────────────────────────────────────────────
print("Training model …")

mlb = MultiLabelBinarizer()
y   = mlb.fit_transform(movies["genre_new"])

xtrain, xval, ytrain, yval = train_test_split(
    movies["clean_plot"], y, test_size=0.2, random_state=9
)

tfidf = TfidfVectorizer(max_df=0.8, max_features=10000)
xtrain_tfidf = tfidf.fit_transform(xtrain)
source venv/bin/activate
clf = OneVsRestClassifier(LogisticRegression())
clf.fit(xtrain_tfidf, ytrain)

THRESHOLD = 0.3
print("Model ready ✓")


# ──────────────────────────────────────────────
# 5. FastAPI app
# ──────────────────────────────────────────────
app = FastAPI(title="Movie Genre Predictor")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class MoviePlot(BaseModel):
    plot: str


@app.post("/predict")
def predict_genre(data: MoviePlot):
    q = remove_stopwords(clean_text(data.plot))
    vec   = tfidf.transform([q])
    proba = clf.predict_proba(vec)
    encoded = (proba >= THRESHOLD).astype(int)
    genres  = mlb.inverse_transform(encoded)
    return {"genre": list(genres[0]) if genres and genres[0] else []}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
