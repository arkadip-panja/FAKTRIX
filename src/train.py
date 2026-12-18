"""Train & benchmark Tier 1 Classical NLP+ML models (Logistic Regression, Passive-Aggressive, Naive Bayes)
for FAKTRIX using TF-IDF (uni/bigrams) + stylometric cues.

Usage:
    # Quick out-of-the-box demo on included sample_news.csv:
    python -m src.train --demo

    # Full training on WELFake CSV (columns: title, text, label):
    python -m src.train --dataset welfake --csv data/WELFake_Dataset.csv

    # Full training on ISOT CSVs (True.csv and Fake.csv):
    python -m src.train --dataset isot --true-csv data/True.csv --fake-csv data/Fake.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MinMaxScaler

from src.config import CLASSICAL_MODEL_PATH, METRICS_PATH, MODELS_DIR, RANDOM_STATE, SAMPLE_DATA_PATH, TEST_SIZE
from src.preprocess import clean_text, fuse_title_and_body, stylometric_matrix


class CleanTextTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [clean_text(str(x)) for x in X]


class StylometricTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return stylometric_matrix(X)


def load_dataset(args: argparse.Namespace) -> Tuple[pd.Series, pd.Series]:
    if args.demo:
        df = pd.read_csv(SAMPLE_DATA_PATH)
    elif args.dataset == "welfake":
        df = pd.read_csv(args.csv)
        # WELFake uses columns: title, text, label (0 = real, 1 = fake)
        df = df.dropna(subset=["label"]).copy()
    elif args.dataset == "isot":
        df_true = pd.read_csv(args.true_csv)
        df_fake = pd.read_csv(args.fake_csv)
        df_true["label"] = 0
        df_fake["label"] = 1
        df = pd.concat([df_true, df_fake], ignore_index=True)
    else:
        raise ValueError(f"Unsupported dataset mode: {args.dataset}")

    df["title"] = df.get("title", "").fillna("")
    df["text"] = df.get("text", "").fillna("")
    X = pd.Series([fuse_title_and_body(t, b) for t, b in zip(df["title"], df["text"])])
    y = df["label"].astype(int)
    return X, y


def build_feature_union(max_features: int = 25000) -> FeatureUnion:
    return FeatureUnion(
        transformer_list=[
            (
                "tfidf",
                Pipeline([
                    ("clean", CleanTextTransformer()),
                    (
                        "vec",
                        TfidfVectorizer(
                            ngram_range=(1, 2),
                            max_features=max_features,
                            sublinear_tf=True,
                            stop_words="english",
                        ),
                    ),
                ]),
            ),
            (
                "stylometry",
                Pipeline([
                    ("extract", StylometricTransformer()),
                    ("scale", MinMaxScaler()),
                ]),
            ),
        ]
    )


def evaluate_models(X_train, X_test, y_train, y_test, max_features: int) -> Tuple[str, Pipeline, Dict]:
    candidates = {
        "logistic_regression": LogisticRegression(max_iter=1000, C=2.0, random_state=RANDOM_STATE),
        "passive_aggressive": CalibratedClassifierCV(
            PassiveAggressiveClassifier(max_iter=1000, random_state=RANDOM_STATE),
            cv=3,
        ),
        "multinomial_nb": MultinomialNB(alpha=0.5),
    }

    results: Dict[str, Dict[str, float]] = {}
    best_name = ""
    best_f1 = -1.0
    best_pipeline = None

    cv_splits = min(5, int(y_train.value_counts().min()))
    skf = StratifiedKFold(n_splits=max(2, cv_splits), shuffle=True, random_state=RANDOM_STATE)

    for name, clf in candidates.items():
        pipe = Pipeline([
            ("features", build_feature_union(max_features=max_features)),
            ("clf", clf),
        ])
        cv_f1 = float(cross_val_score(pipe, X_train, y_train, cv=skf, scoring="f1").mean())
        pipe.fit(X_train, y_train)

        preds = pipe.predict(X_test)
        probs = pipe.predict_proba(X_test)[:, 1]
        metrics = {
            "cv_f1": round(cv_f1, 4),
            "test_accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "test_precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "test_recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
            "test_f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        }
        results[name] = metrics
        print(f"\n=== {name} ===")
        print(json.dumps(metrics, indent=2))
        print(classification_report(y_test, preds, target_names=["REAL", "FAKE"], zero_division=0))

        if metrics["test_f1"] > best_f1:
            best_f1 = metrics["test_f1"]
            best_name = name
            best_pipeline = pipe

    return best_name, best_pipeline, results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FAKTRIX classical NLP + ML models.")
    parser.add_argument("--demo", action="store_true", help="Train quickly on bundled data/sample_news.csv")
    parser.add_argument("--dataset", choices=["welfake", "isot"], default="welfake")
    parser.add_argument("--csv", type=Path, help="Path to WELFake CSV")
    parser.add_argument("--true-csv", type=Path, help="Path to ISOT True.csv")
    parser.add_argument("--fake-csv", type=Path, help="Path to ISOT Fake.csv")
    parser.add_argument("--max-features", type=int, default=25000)
    args = parser.parse_args()

    X, y = load_dataset(args)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    best_name, best_pipeline, all_metrics = evaluate_models(
        X_train, X_test, y_train, y_test, max_features=args.max_features
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model_name": best_name, "pipeline": best_pipeline}, CLASSICAL_MODEL_PATH)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump({"best_model": best_name, "models": all_metrics}, f, indent=2)

    print(f"\nSaved best model ({best_name}) -> {CLASSICAL_MODEL_PATH}")
    print(f"Saved evaluation metrics -> {METRICS_PATH}")


if __name__ == "__main__":
    main()
