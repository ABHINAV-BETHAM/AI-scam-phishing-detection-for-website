from __future__ import annotations

import re

import joblib
import nltk

from src.config import TEXT_MODEL_PATH

TACTICS = {
    "urgency": ("urgent", "immediately", "act now", "within 24 hours", "final notice"),
    "threat": ("suspended", "blocked", "locked", "legal action", "arrest"),
    "prize": ("won", "winner", "lottery", "prize", "reward"),
    "credentials": ("otp", "password", "pin", "verification code", "login"),
    "financial": ("bank", "payment", "refund", "tax", "kyc", "bitcoin"),
    "impersonation": ("support team", "customer service", "official", "government"),
}


def clean_text(text: str) -> str:
    text = re.sub(r"http[s]?://\S+", " link ", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    return " ".join(text.lower().split())


def extract_tactics(text: str) -> dict[str, list[str]]:
    lower = text.lower()
    return {
        category: [phrase for phrase in phrases if phrase in lower]
        for category, phrases in TACTICS.items()
        if any(phrase in lower for phrase in phrases)
    }


class TextAnalyzer:
    def __init__(self, model_path=TEXT_MODEL_PATH):
        self.model_path = model_path
        self.model = joblib.load(model_path) if model_path.exists() else None
        self.nlp = None
        try:
            import spacy
            self.nlp = spacy.load("en_core_web_sm")
        except Exception:
            self.nlp = None

    def analyze(self, text: str) -> dict:
        tactics = extract_tactics(text)
        entities = []
        if self.nlp:
            doc = self.nlp(text)
            entities = [{"text": ent.text, "label": ent.label_} for ent in doc.ents]
        if self.model:
            probability = float(self.model.predict_proba([clean_text(text)])[0][1])
        else:
            probability = min(0.95, 0.15 + 0.12 * sum(len(v) for v in tactics.values()))
        return {
            "ml_probability": probability,
            "tactics": tactics,
            "entities": entities,
            "clean_text": clean_text(text),
        }
