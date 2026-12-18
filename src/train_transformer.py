"""Fine-tune DistilBERT (Tier 3 Primary Engine) for FAKTRIX on WELFake or ISOT.

Recommended to run on GPU (e.g., Google Colab T4 / local CUDA GPU).

Usage:
    python -m src.train_transformer --csv data/WELFake_Dataset.csv --epochs 3 --batch-size 16
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from src.config import RANDOM_STATE, TEST_SIZE, TRANSFORMER_MODEL_DIR
from src.preprocess import fuse_title_and_body, strip_source_leakage


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="binary", zero_division=0)
    acc = accuracy_score(labels, preds)
    return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT for FAKTRIX.")
    parser.add_argument("--csv", type=Path, required=True, help="CSV with title, text, label columns")
    parser.add_argument("--model-name", type=str, default="distilbert-base-uncased")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--sample-limit", type=int, default=0, help="Optional row cap for quick GPU experiments")
    args = parser.parse_args()

    df = pd.read_csv(args.csv).dropna(subset=["label"]).copy()
    if args.sample_limit > 0:
        df = df.sample(n=min(args.sample_limit, len(df)), random_state=RANDOM_STATE)

    df["title"] = df.get("title", "").fillna("")
    df["text"] = df.get("text", "").fillna("")
    df["combined"] = [
        strip_source_leakage(fuse_title_and_body(t, b))
        for t, b in zip(df["title"], df["text"])
    ]
    df["label"] = df["label"].astype(int)

    train_df, val_df = train_test_split(
        df[["combined", "label"]],
        test_size=TEST_SIZE,
        stratify=df["label"],
        random_state=RANDOM_STATE,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    def tokenize(batch):
        return tokenizer(batch["combined"], truncation=True, max_length=args.max_length)

    train_ds = Dataset.from_pandas(train_df.reset_index(drop=True)).map(tokenize, batched=True)
    val_ds = Dataset.from_pandas(val_df.reset_index(drop=True)).map(tokenize, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=2,
        id2label={0: "REAL", 1: "FAKE"},
        label2id={"REAL": 0, "FAKE": 1},
    )

    training_args = TrainingArguments(
        output_dir=str(TRANSFORMER_MODEL_DIR / "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        fp16=torch.cuda.is_available(),
        logging_steps=50,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    trainer.train()
    eval_metrics = trainer.evaluate()
    print("Validation Metrics:", eval_metrics)

    TRANSFORMER_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(TRANSFORMER_MODEL_DIR))
    tokenizer.save_pretrained(str(TRANSFORMER_MODEL_DIR))
    print(f"Saved fine-tuned DistilBERT model -> {TRANSFORMER_MODEL_DIR}")


if __name__ == "__main__":
    main()
