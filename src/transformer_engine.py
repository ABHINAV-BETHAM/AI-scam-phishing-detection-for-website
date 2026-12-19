from __future__ import annotations

from functools import lru_cache

from src.config import MODEL_NAME


@lru_cache(maxsize=1)
def load_classifier():
    try:
        from transformers import pipeline
        return pipeline("sentiment-analysis", model=MODEL_NAME, tokenizer=MODEL_NAME)
    except Exception:
        return None


def transformer_score(text: str) -> dict:
    classifier = load_classifier()
    if classifier is None:
        return {"available": False, "score": 0.0, "label": "offline fallback"}
    try:
        result = classifier(text[:512])[0]
        negative = result["label"].upper() in {"NEGATIVE", "LABEL_0"}
        score = float(result["score"]) if negative else 1.0 - float(result["score"])
        return {"available": True, "score": score, "label": result["label"]}
    except Exception:
        return {"available": False, "score": 0.0, "label": "offline fallback"}
