from __future__ import annotations

from src.config import LOW_RISK_MAX, MEDIUM_RISK_MAX


def risk_level(score: float) -> str:
    if score <= LOW_RISK_MAX:
        return "Low Risk (Safe)"
    if score <= MEDIUM_RISK_MAX:
        return "Medium Risk (Suspicious)"
    return "High Risk (Phishing/Scam)"


def combine_url(url_result: dict) -> dict:
    score = float(url_result["score"])
    return {
        "score": round(score, 1),
        "level": risk_level(score),
        "components": {"url_model": url_result["probability"] * 100, "heuristics": score},
        "explanations": url_result["explanations"],
        "features": url_result["features"],
        "metadata": url_result["metadata"],
        "recommendations": [
            "Do not enter credentials or download files.",
            "Visit the site only by typing the official address yourself.",
            "Verify the domain and TLS certificate before continuing.",
        ],
    }


def combine_text(text_result: dict, transformer_result: dict) -> dict:
    ml = text_result["ml_probability"] * 100
    transformer = transformer_result["score"] * 100
    tactic_score = min(45, 8 * sum(len(v) for v in text_result["tactics"].values()))
    score = 0.55 * ml + 0.25 * transformer + 0.20 * tactic_score
    explanations = [
        f"{category.title()} tactic: {', '.join(phrases)}"
        for category, phrases in text_result["tactics"].items()
    ]
    if transformer_result["available"]:
        explanations.append(f"Transformer signal: {transformer_result['label']}.")
    return {
        "score": round(score, 1),
        "level": risk_level(score),
        "components": {"ml": ml, "transformer": transformer, "tactics": tactic_score},
        "explanations": explanations,
        "recommendations": [
            "Do not share OTPs, passwords, PINs, or payment details.",
            "Contact the organization using a known official channel.",
            "Do not click links or call numbers supplied in the message.",
        ],
    }
