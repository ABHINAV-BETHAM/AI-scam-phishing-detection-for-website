from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from urllib.parse import urlsplit

import joblib
import numpy as np
import tldextract

from src.config import URL_MODEL_PATH

FEATURE_NAMES = [
    "url_length", "hostname_length", "path_length", "subdomain_count",
    "dot_count", "hyphen_count", "at_symbol", "digit_ratio",
    "url_entropy", "domain_entropy", "ip_host", "suspicious_tld",
    "https", "double_slash_redirect", "phishing_keyword_count",
    "brand_impersonation",
]
SUSPICIOUS_TLDS = {"zip", "review", "click", "country", "gq", "tk", "xyz", "top"}
PHISHING_WORDS = ("login", "verify", "update", "secure", "bank", "account", "kyc")
BRANDS = ("paypal", "amazon", "google", "apple", "microsoft", "netflix")
BRAND_MISSPELLINGS = ("paypa1", "arnazon", "g00gle", "app1e", "micr0soft", "netf1ix")


def normalize_url(value: str) -> str:
    value = value.strip()
    value = re.sub(r"(?i)^hxxps?", lambda m: "https" if m.group(0).lower() == "hxxps" else "http", value)
    value = re.sub(r"\[\.\]", ".", value)
    value = re.sub(r"\(\.\)", ".", value)
    if "://" not in value:
        value = "http://" + value
    return value


def entropy(value: str) -> float:
    if not value:
        return 0.0
    counts = Counter(value)
    length = len(value)
    return -sum((count / length) * math.log2(count / length) for count in counts.values())


def extract_url_features(raw_url: str) -> dict[str, float]:
    url = normalize_url(raw_url)
    parsed = urlsplit(url)
    host = parsed.hostname or ""
    ext = tldextract.extract(url)
    domain = ".".join(part for part in (ext.domain, ext.suffix) if part)
    lower_url = url.lower()
    try:
        ip_host = float(ipaddress.ip_address(host).version in (4, 6))
    except ValueError:
        ip_host = 0.0
    brand_impersonation = float(
        any(spelling in host.lower() for spelling in BRAND_MISSPELLINGS)
        or any(brand in host.lower() and brand not in domain for brand in BRANDS)
    )
    return {
        "url_length": float(len(url)),
        "hostname_length": float(len(host)),
        "path_length": float(len(parsed.path)),
        "subdomain_count": float(len([p for p in ext.subdomain.split(".") if p])),
        "dot_count": float(url.count(".")),
        "hyphen_count": float(url.count("-")),
        "at_symbol": float("@" in url),
        "digit_ratio": float(sum(ch.isdigit() for ch in url) / max(len(url), 1)),
        "url_entropy": entropy(url),
        "domain_entropy": entropy(domain),
        "ip_host": ip_host,
        "suspicious_tld": float(ext.suffix.lower() in SUSPICIOUS_TLDS),
        "https": float(parsed.scheme.lower() == "https"),
        "double_slash_redirect": float("//" in parsed.path),
        "phishing_keyword_count": float(sum(word in lower_url for word in PHISHING_WORDS)),
        "brand_impersonation": brand_impersonation,
    }


class URLThreatAnalyzer:
    def __init__(self, model_path=URL_MODEL_PATH):
        self.model_path = model_path
        self.model = joblib.load(model_path) if model_path.exists() else None

    def analyze(self, raw_url: str) -> dict:
        features = extract_url_features(raw_url)
        normalized_url = normalize_url(raw_url)
        ext = tldextract.extract(normalized_url)
        vector = np.array([[features[name] for name in FEATURE_NAMES]])
        if self.model is not None:
            probability = float(self.model.predict_proba(vector)[0][1])
            ml_score = probability * 100
        else:
            ml_score = 0.0
        heuristic = (
            features["ip_host"] * 24
            + features["suspicious_tld"] * 20
            + features["brand_impersonation"] * 28
            + features["at_symbol"] * 18
            + features["double_slash_redirect"] * 15
            + min(features["phishing_keyword_count"] * 7, 21)
            + (14 if features["url_length"] > 90 else 0)
            + (10 if not features["https"] else 0)
        )
        score = min(100.0, 0.65 * ml_score + 0.35 * heuristic)
        explanations = []
        if features["ip_host"]: explanations.append("The host is a numeric IP address.")
        if features["suspicious_tld"]: explanations.append("The domain uses a commonly abused TLD.")
        if features["brand_impersonation"]: explanations.append("The hostname resembles a known brand with altered spelling.")
        if features["at_symbol"]: explanations.append("The URL contains an @ symbol that can obscure its real destination.")
        if features["double_slash_redirect"]: explanations.append("The path contains a double-slash redirect.")
        if features["phishing_keyword_count"]: explanations.append("The URL contains account/security lure keywords.")
        if not features["https"]: explanations.append("The URL does not use HTTPS.")
        return {
            "score": round(score, 1),
            "probability": round(ml_score / 100, 3),
            "features": features,
            "explanations": explanations,
            "normalized_url": normalized_url,
            "metadata": {
                "subdomain": ext.subdomain,
                "domain": ext.domain,
                "suffix": ext.suffix,
                "registered_domain": ext.top_domain_under_public_suffix,
            },
        }
