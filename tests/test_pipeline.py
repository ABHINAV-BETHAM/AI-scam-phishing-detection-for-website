from __future__ import annotations

import pytest

from src.html_inspector import inspect_html, safe_live_fetch
from src.risk_engine import combine_text, combine_url, risk_level
from src.text_analyzer import TextAnalyzer
from src.transformer_engine import transformer_score
from src.url_analyzer import URLThreatAnalyzer, extract_url_features


def test_url_features_and_scoring():
    features = extract_url_features("hxxp://paypa1[.]example[.]xyz/login")
    assert features["url_length"] > 0
    assert features["brand_impersonation"] == 1
    result = URLThreatAnalyzer().analyze("https://example.com/")
    assert 0 <= result["score"] <= 100


def test_html_fixtures():
    safe = inspect_html(open("data/mock_html/safe_page.html", encoding="utf-8").read())
    risky = inspect_html(open("data/mock_html/phishing_login.html", encoding="utf-8").read())
    assert safe["password_fields"] == 0
    assert risky["password_fields"] == 1
    assert risky["external_actions"]


def test_text_fallback_and_transformer():
    result = TextAnalyzer().analyze("Urgent: verify your OTP immediately")
    assert result["tactics"]["urgency"]
    assert result["ml_probability"] > 0
    assert isinstance(transformer_score("urgent account verification"), dict)


def test_risk_thresholds():
    assert risk_level(34) == "Low Risk (Safe)"
    assert risk_level(35) == "Medium Risk (Suspicious)"
    assert risk_level(70) == "High Risk (Phishing/Scam)"


def test_safe_fetch_blocks_non_allowlisted_host():
    with pytest.raises(ValueError):
        safe_live_fetch("https://malicious.example/")
