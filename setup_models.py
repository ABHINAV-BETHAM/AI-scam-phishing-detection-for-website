from __future__ import annotations

import subprocess
import sys


def run(command: list[str]) -> None:
    subprocess.run(command, check=True)


def main() -> None:
    import nltk

    for corpus in ("punkt", "punkt_tab", "stopwords", "wordnet"):
        nltk.download(corpus, quiet=True)
    print("NLTK corpora ready.")

    try:
        import spacy
        spacy.load("en_core_web_sm")
        print("spaCy model already available.")
    except Exception:
        run([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])
        print("spaCy model downloaded.")

    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from src.config import MODEL_NAME
        AutoTokenizer.from_pretrained(MODEL_NAME)
        AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
        print("Transformer model cached.")
    except Exception as exc:
        print(f"Transformer cache verification skipped: {exc}")
        print("The application will use the offline fallback when the model is unavailable.")


if __name__ == "__main__":
    main()
