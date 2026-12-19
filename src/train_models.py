from __future__ import annotations

import json
import random
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

from src.text_analyzer import clean_text
from src.url_analyzer import FEATURE_NAMES, extract_url_features

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"


def url_dataset() -> tuple[list[list[float]], list[int]]:
    rng = random.Random(42)
    safe_hosts = [
        "example.com", "www.example.org", "docs.python.org", "github.com",
        "www.microsoft.com", "www.amazon.com", "news.ycombinator.com",
        "www.wikipedia.org", "support.google.com", "www.apple.com",
    ]
    safe_paths = [
        "", "/about", "/docs", "/products", "/help", "/account/settings",
        "/news/technology", "/library/python", "/checkout/receipt",
    ]
    risky_hosts = [
        "paypa1-login-secure.xyz", "arnazon-account.top",
        "g00gle-verify.click", "bank-kyc.review", "apple-support.tk",
        "microsoft-secure.xyz", "netf1ix-billing.top", "login-example.xyz",
    ]
    risky_paths = [
        "/verify", "/login", "/account/update", "/secure/kyc",
        "/bank/verify", "/checkout/login", "/payment/confirm",
        "//redirect", "/account?next=https://example.com",
    ]
    urls = []
    labels = []
    for index in range(500):
        host = rng.choice(safe_hosts)
        path = rng.choice(safe_paths)
        query = f"?id={rng.randint(100, 99999)}" if index % 3 == 0 else ""
        urls.append(f"https://{host}{path}{query}")
        labels.append(0)
    for index in range(500):
        if index % 5 == 0:
            host = f"192.168.{rng.randint(1, 254)}.{rng.randint(1, 254)}"
        elif index % 5 == 1:
            host = f"example.com@{rng.choice(risky_hosts)}"
        else:
            host = rng.choice(risky_hosts)
        path = rng.choice(risky_paths)
        scheme = "http" if index % 4 == 0 else "https"
        urls.append(f"{scheme}://{host}{path}")
        labels.append(1)
    vectors = [[extract_url_features(url)[name] for name in FEATURE_NAMES] for url in urls]
    return vectors, labels


def text_dataset() -> tuple[list[str], list[int]]:
    rng = random.Random(43)
    safe_templates = [
        "Your receipt for order {number} is attached.",
        "Meeting moved to {day} at {time}.",
        "Thanks for your payment. Your invoice {number} is available.",
        "Your package arrives on {day}. Tracking: {number}.",
        "The team lunch is scheduled for {day}.",
        "Please review the attached report before {day}.",
        "Your monthly statement is ready in your official account.",
        "The support team sent a status update for ticket {number}.",
        "A refund of ${amount} was issued to your original payment method.",
        "Your appointment is confirmed for {day} at {time}.",
    ]
    risky_templates = [
        "Urgent: your account is suspended. Verify your OTP immediately.",
        "You won a lottery prize! Send your bank details and PIN now.",
        "Final notice: KYC update required. Click the link and enter password.",
        "Official support: your payment is blocked. Call now and share verification code.",
        "Congratulations winner! Claim reward by sending bitcoin and login details.",
        "Security alert: your bank account locked. Act now or face legal action.",
        "Your package fee is overdue. Pay ${amount} and submit your OTP.",
        "Tax refund available. Confirm your account, password, and card PIN.",
        "Limited-time reward: transfer ${amount} to claim your prize.",
        "Your Netflix account is blocked. Login now or lose access today.",
    ]
    texts = []
    labels = []
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    times = ["9 AM", "11 AM", "3 PM", "5 PM"]
    for _ in range(500):
        template = rng.choice(safe_templates)
        texts.append(template.format(
            number=rng.randint(1000, 99999),
            day=rng.choice(days),
            time=rng.choice(times),
            amount=rng.randint(10, 500),
        ))
        labels.append(0)
    for _ in range(500):
        template = rng.choice(risky_templates)
        texts.append(template.format(amount=rng.randint(10, 500)))
        labels.append(1)
    return [clean_text(text) for text in texts], labels


def train_url_model() -> dict:
    X, y = url_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    model = Pipeline([
        ("scale", StandardScaler()),
        ("classifier", RandomForestClassifier(n_estimators=120, random_state=42)),
    ])
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, predicted),
        "precision": precision_score(y_test, predicted, zero_division=0),
        "recall": recall_score(y_test, predicted, zero_division=0),
        "f1": f1_score(y_test, predicted, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, predicted).tolist(),
        "training_samples": len(X_train),
        "holdout_samples": len(X_test),
        "cross_validation_f1_mean": float(
            cross_val_score(model, X, y, cv=5, scoring="f1", n_jobs=-1).mean()
        ),
    }
    joblib.dump(model, MODELS / "url_model.joblib")
    (MODELS / "url_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def train_text_model() -> dict:
    X, y = text_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=2500)),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, predicted),
        "precision": precision_score(y_test, predicted, zero_division=0),
        "recall": recall_score(y_test, predicted, zero_division=0),
        "f1": f1_score(y_test, predicted, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, predicted).tolist(),
        "training_samples": len(X_train),
        "holdout_samples": len(X_test),
        "cross_validation_f1_mean": float(
            cross_val_score(model, X, y, cv=5, scoring="f1", n_jobs=-1).mean()
        ),
    }
    joblib.dump(model, MODELS / "text_model.joblib")
    (MODELS / "text_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    MODELS.mkdir(parents=True, exist_ok=True)
    url_metrics = train_url_model()
    text_metrics = train_text_model()
    print("URL metrics:", json.dumps(url_metrics, indent=2))
    print("Text metrics:", json.dumps(text_metrics, indent=2))


if __name__ == "__main__":
    main()
