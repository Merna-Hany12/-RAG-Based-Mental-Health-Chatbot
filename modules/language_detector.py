"""
Module 1 — Language Detection
==============================
Multi-class classifier using TF-IDF Vectorizer + Logistic Regression.
Trained on the Language Identification dataset from Hugging Face.

Supported languages (top 10 most common in the dataset):
    English, Arabic, French, Spanish, German, Italian,
    Portuguese, Russian, Turkish, Hindi

Usage:
    from modules.language_detector import LanguageDetector
    detector = LanguageDetector()
    result = detector.predict("I feel very anxious today")
    # → {"language": "English", "code": "en", "confidence": 0.97}
"""

from __future__ import annotations

import os
import re
import string
import logging
import joblib
import numpy as np
from pathlib import Path
from typing import Dict, Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.calibration import CalibratedClassifierCV

logger = logging.getLogger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────────
MODEL_PATH = Path(__file__).parent.parent / "models" / "language_detection_pipeline.pkl"
# Mapping: dataset label → ISO code + display name
LANG_NAMES = {
    "ar":"Arabic","bg":"Bulgarian","de":"German","el":"Greek",
    "en":"English","es":"Spanish","fr":"French","hi":"Hindi",
    "it":"Italian","ja":"Japanese","nl":"Dutch","pl":"Polish",
    "pt":"Portuguese","ru":"Russian","sw":"Swahili","th":"Thai",
    "tr":"Turkish","ur":"Urdu","vi":"Vietnamese","zh":"Chinese"
}
LANG_META = {
    code: {
        "code": code,
        "display": name
    }
    for code, name in LANG_NAMES.items()
}

# Characters to keep for language features (letters + spaces)
_KEEP = re.compile(r"[^\w\s]", flags=re.UNICODE)


# ── Preprocessing ──────────────────────────────────────────────────────────────
def preprocess(text: str) -> str:
    """Minimal cleaning — keep Unicode letters so character n-grams stay meaningful."""
    text = text.lower().strip()
    text = _KEEP.sub(" ", text)
    text = re.sub(r"\s+", " ", text)
    return text


# ── Model Building ─────────────────────────────────────────────────────────────
def build_pipeline() -> Pipeline:
    """
    TF-IDF on character n-grams (2-5) + Logistic Regression.
    Strong baseline for multilingual language detection.
    """

    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(2, 4),
                max_features=100_000,
                sublinear_tf=True,
                min_df=2,
                lowercase=True,
            ),
        ),
        (
            "clf",
            CalibratedClassifierCV(
                estimator=LinearSVC(
                    C=1.0,
                    max_iter=2000,
                    dual=True,
                    random_state=42,
                ),
                cv=3,
                method="sigmoid",
            ),
        ),
    ])


# ── Training ───────────────────────────────────────────────────────────────────
def train(save: bool = True) -> Pipeline:
    """
    Load the Language Identification dataset, train the pipeline,
    optionally save to disk, and return the fitted pipeline.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("Run: pip install datasets")

    logger.info("Loading Language Identification dataset …")
    ds = load_dataset("papluca/language-identification", split="train")
    df = ds.to_pandas()

    # Keep only the 10 target languages
    target_langs = list(LANG_META.keys())
    # dataset uses ISO codes as labels → map back to display names
    code_to_name = {v["code"]: k for k, v in LANG_META.items()}
    df = df[df["labels"].isin(code_to_name.keys())].copy()
    df["language"] = df["labels"].map(code_to_name)
    df["text_clean"] = df["text"].apply(preprocess)

    logger.info(f"Training on {len(df):,} samples across {df['language'].nunique()} languages")

    X = df["text_clean"].tolist()
    y = df["language"].tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.1, stratify=y, random_state=42
    )

    pipeline = build_pipeline()
    logger.info("Fitting TF-IDF + Logistic Regression …")
    pipeline.fit(X_train, y_train)

    # Evaluation
    y_pred = pipeline.predict(X_test)
    logger.info("\n" + classification_report(y_test, y_pred))

    if save:
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, MODEL_PATH)
        logger.info(f"Model saved → {MODEL_PATH}")

    return pipeline


# ── Detector Class ─────────────────────────────────────────────────────────────
class LanguageDetector:
    """
    High-level wrapper around the TF-IDF language classifier.

    Auto-loads a pre-trained model from disk; trains one if not found.
    """

    def __init__(self, model_path: Path = MODEL_PATH):
        self._pipeline: Pipeline | None = None
        self._model_path = model_path
        self._load_or_train()

    # ── Private helpers ────────────────────────────────────────────────────────
    def _load_or_train(self) -> None:
        if self._model_path.exists():
            logger.info(f"Loading language detector from {self._model_path}")
            self._pipeline = joblib.load(self._model_path)
        else:
            logger.warning("No saved model found — training from scratch …")
            self._pipeline = train(save=True)

    # ── Public API ─────────────────────────────────────────────────────────────
    def predict(self, text: str) -> Dict[str, Any]:
        """
        Classify the language of *text*.

        Returns
        -------
        {
            "language": "English",
            "code": "en",
            "confidence": 0.97,
            "all_probs": {"English": 0.97, "French": 0.02, ...}
        }
        """
        if not text or not text.strip():
            return {"language": "English", "code": "en", "confidence": 0.0, "all_probs": {}}

        cleaned = preprocess(text)
        proba = self._pipeline.predict_proba([cleaned])[0]
        classes = self._pipeline.classes_

        # Sort by probability descending
        prob_dict = {cls: float(p) for cls, p in zip(classes, proba)}
        top_lang = max(prob_dict, key=prob_dict.get)
        meta = LANG_META.get(top_lang, {"code": "en", "display": top_lang})

        return {
            "language":  meta["display"],
            "code":      meta["code"],
            "confidence": round(prob_dict[top_lang], 4),
            "all_probs":  {k: round(v, 4) for k, v in
                           sorted(prob_dict.items(), key=lambda x: -x[1])[:5]},
        }

    def batch_predict(self, texts: list[str]) -> list[Dict[str, Any]]:
        """Predict language for a list of texts (more efficient than looping)."""
        return [self.predict(t) for t in texts]


# ── CLI entry-point ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO)

    if len(sys.argv) > 1 and sys.argv[1] == "--train":
        train(save=True)
    else:
        detector = LanguageDetector()
        samples = [
            "I feel very anxious and cannot sleep.",
            "أشعر بالقلق الشديد ولا أستطيع النوم.",
            "Je me sens très anxieux et je ne peux pas dormir.",
            "Me siento muy ansioso y no puedo dormir.",
            "Ich fühle mich sehr ängstlich und kann nicht schlafen.",
        ]
        print("\n=== Language Detection Test ===")
        for s in samples:
            r = detector.predict(s)
            print(f"  [{r['code']}] {r['language']:12} ({r['confidence']:.2%}) → {s[:60]}")
