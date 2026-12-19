from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import ROOT
from src.history_manager import append_scan, read_history
from src.html_inspector import inspect_html, safe_live_fetch
from src.risk_engine import combine_text, combine_url
from src.text_analyzer import TextAnalyzer
from src.transformer_engine import transformer_score
from src.url_analyzer import URLThreatAnalyzer
from src.visualizations import feature_importance, model_metrics, score_distribution, threat_distribution

st.set_page_config(page_title="AI Scam & Phishing Detector", page_icon="shield", layout="wide")
st.markdown("""
<style>
.stApp { background: #07111f; color: #e6edf7; }
.risk-card { padding: 1.2rem; border-radius: 12px; background: #11243b; border: 1px solid #244763; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def url_analyzer():
    return URLThreatAnalyzer()


@st.cache_resource
def text_analyzer():
    return TextAnalyzer()


def risk_card(result: dict) -> None:
    st.markdown(
        f"<div class='risk-card'><h2>{result['level']}</h2>"
        f"<h1>{result['score']:.1f}/100</h1></div>",
        unsafe_allow_html=True,
    )
    st.progress(min(100, max(0, int(result["score"]))))


def save_scan(kind: str, value: str, result: dict) -> None:
    append_scan(kind, value, result["score"], result["level"])


st.title("AI Scam & Phishing Detection")
st.caption("Offline-first static analysis with explainable 0-100 threat scores.")
tabs = st.tabs(["URL Scanner", "Message Scanner", "HTML Inspector", "Batch Scanner", "Analytics"])

with tabs[0]:
    st.subheader("Static URL Threat Analyzer")
    url = st.text_input("URL", placeholder="https://example.com")
    if st.button("Scan URL", type="primary"):
        result = combine_url(url_analyzer().analyze(url))
        risk_card(result)
        st.write("**Domain metadata**")
        st.json(result["metadata"])
        st.write("**Feature breakdown**")
        st.bar_chart(result["features"])
        st.write("**Explanations**")
        st.write("\n".join(f"- {item}" for item in result["explanations"]) or "- No strong red flags.")
        st.write("**Safety recommendations**")
        st.write("\n".join(f"- {item}" for item in result["recommendations"]))
        save_scan("url", url, result)

with tabs[1]:
    st.subheader("Email / SMS Scam Scanner")
    message = st.text_area("Paste message", height=180)
    if st.button("Scan message", type="primary"):
        text_result = text_analyzer().analyze(message)
        transformer_result = transformer_score(message)
        result = combine_text(text_result, transformer_result)
        risk_card(result)
        st.write("**Detected tactics**")
        st.json(text_result["tactics"])
        st.write("**Entities**")
        st.json(text_result["entities"])
        st.write("**Model signals**")
        st.json(result["components"])
        st.write("**Safety advice**")
        st.write("\n".join(f"- {item}" for item in result["recommendations"]))
        save_scan("message", message, result)

with tabs[2]:
    st.subheader("Offline HTML Page Inspector")
    fixture = st.selectbox("Fixture", ["Paste / upload", "safe_page.html", "phishing_login.html"])
    html = ""
    if fixture == "Paste / upload":
        uploaded = st.file_uploader("Upload HTML", type=["html", "htm"])
        html = uploaded.getvalue().decode("utf-8") if uploaded else st.text_area("HTML source")
    else:
        html = (ROOT / "data" / "mock_html" / fixture).read_text(encoding="utf-8")
    if st.toggle("Allow safe live fetch (example.com only)", value=False):
        fetch_url = st.text_input("Benign URL", "https://example.com/")
        if st.button("Fetch and inspect"):
            try:
                html = safe_live_fetch(fetch_url)
            except Exception as exc:
                st.error(str(exc))
    if st.button("Inspect HTML", type="primary"):
        result = inspect_html(html)
        st.metric("HTML threat score", result["score"])
        st.write("\n".join(f"- {item}" for item in result["findings"]) or "- No suspicious indicators.")
        st.json({key: value for key, value in result.items() if key not in {"findings", "score"}})

with tabs[3]:
    st.subheader("Batch Scanner")
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded:
        frame = pd.read_csv(uploaded)
        kind = st.selectbox("Input type", ["url", "message"])
        column = st.selectbox("Input column", frame.columns)
        if st.button("Run batch scan"):
            rows = []
            for value in frame[column].astype(str):
                if kind == "url":
                    result = combine_url(url_analyzer().analyze(value))
                else:
                    text_result = text_analyzer().analyze(value)
                    result = combine_text(text_result, transformer_score(value))
                rows.append({"input": value, "score": result["score"], "level": result["level"]})
            output = pd.DataFrame(rows)
            st.dataframe(output, use_container_width=True)
            st.download_button("Download report", output.to_csv(index=False), "scan_report.csv")

with tabs[4]:
    st.subheader("Analytics & Model Performance")
    history = read_history()
    col1, col2 = st.columns(2)
    with col1:
        st.pyplot(threat_distribution(history))
    with col2:
        st.pyplot(score_distribution(history))
    metrics = model_metrics()
    if metrics:
        st.json(metrics)
        matrix = metrics["confusion_matrix"]
        import matplotlib.pyplot as plt
        import seaborn as sns
        fig, ax = plt.subplots()
        sns.heatmap(matrix, annot=True, fmt="d", ax=ax)
        ax.set_title("URL confusion matrix")
        st.pyplot(fig)
        st.pyplot(feature_importance())
    else:
        st.info("Run src/train_models.py to generate model metrics.")
