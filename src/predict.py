"""Unified inference and keyword-level explainability engine for FAKTRIX."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from src.config import CLASSICAL_MODEL_PATH, LABEL_MAP, TRANSFORMER_MODEL_DIR
from src.preprocess import clean_text, extract_stylometric_features, fuse_title_and_body, strip_source_leakage


@dataclass
class PredictionResult:
    verdict: str
    confidence: float
    fake_probability: float
    real_probability: float
    engine: str
    stylometric_cues: Dict[str, float]
    top_signals: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "verdict": self.verdict,
            "confidence": round(self.confidence, 4),
            "fake_probability": round(self.fake_probability, 4),
            "real_probability": round(self.real_probability, 4),
            "engine": self.engine,
            "stylometric_cues": self.stylometric_cues,
            "top_signals": self.top_signals,
        }


class FaktrixPredictor:
    """Loads the fine-tuned DistilBERT model if available, otherwise falls back to the classical ML pipeline."""

    def __init__(
        self,
        classical_path: Path = CLASSICAL_MODEL_PATH,
        transformer_dir: Path = TRANSFORMER_MODEL_DIR,
        prefer_transformer: bool = True,
    ) -> None:
        self.engine = "uninitialized"
        self._classical = None
        self._transformer_model = None
        self._tokenizer = None

        if prefer_transformer and transformer_dir.exists() and (transformer_dir / "config.json").exists():
            self._load_transformer(transformer_dir)
        elif classical_path.exists():
            self._load_classical(classical_path)
        else:
            raise FileNotFoundError(
                f"No trained model found at {transformer_dir} or {classical_path}. "
                "Run `python -m src.train --demo` first."
            )

    def _load_classical(self, path: Path) -> None:
        import joblib

        bundle = joblib.load(path)
        self._classical = bundle["pipeline"]
        self.engine = f"classical:{bundle.get('model_name', 'sklearn')}"

    def _load_transformer(self, model_dir: Path) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self._transformer_model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
        self._transformer_model.eval()
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._transformer_model.to(self._device)
        self.engine = "transformer:distilbert"

    def _explain_classical(self, raw_text: str, top_k: int = 6) -> List[Dict[str, Any]]:
        """Extract top contributing n-grams from TF-IDF + linear model coefficients."""
        if self._classical is None:
            return []
        try:
            vec = self._classical.named_steps["features"].transformer_list[0][1].named_steps["vec"]
            clf = self._classical.named_steps["clf"]
            cleaned = clean_text(raw_text)
            tfidf_row = vec.transform([cleaned])
            feature_names = vec.get_feature_names_out()

            if hasattr(clf, "coef_"):
                coefs = clf.coef_[0][: len(feature_names)]
            elif hasattr(clf, "calibrated_classifiers_"):
                base = clf.calibrated_classifiers_[0].estimator
                coefs = base.coef_[0][: len(feature_names)] if hasattr(base, "coef_") else None
            else:
                coefs = None

            if coefs is None:
                return []

            nz_indices = tfidf_row.nonzero()[1]
            scored = []
            for idx in nz_indices:
                contribution = float(tfidf_row[0, idx] * coefs[idx])
                scored.append({
                    "term": str(feature_names[idx]),
                    "impact": round(contribution, 4),
                    "direction": "FAKE" if contribution > 0 else "REAL",
                })
            scored.sort(key=lambda d: abs(d["impact"]), reverse=True)
            return scored[:top_k]
        except Exception:
            return []

    def predict(self, text: str, title: str = "") -> PredictionResult:
        raw_combined = fuse_title_and_body(title, text)
        cues = extract_stylometric_features(raw_combined)

        if self._transformer_model is not None:
            import torch

            cleaned = strip_source_leakage(raw_combined)
            inputs = self._tokenizer(cleaned, return_tensors="pt", truncation=True, max_length=512).to(self._device)
            with torch.no_grad():
                logits = self._transformer_model(**inputs).logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
            real_prob, fake_prob = float(probs[0]), float(probs[1])
            signals: List[Dict[str, Any]] = []
        else:
            probs = self._classical.predict_proba([raw_combined])[0]
            real_prob, fake_prob = float(probs[0]), float(probs[1])
            signals = self._explain_classical(raw_combined)

        pred_idx = 1 if fake_prob >= 0.5 else 0
        confidence = fake_prob if pred_idx == 1 else real_prob

        return PredictionResult(
            verdict=LABEL_MAP[pred_idx],
            confidence=confidence,
            fake_probability=fake_prob,
            real_probability=real_prob,
            engine=self.engine,
            stylometric_cues=cues,
            top_signals=signals,
        )
