from __future__ import annotations

import json

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import joblib

from src.config import ROOT
from src.url_analyzer import FEATURE_NAMES


def threat_distribution(history: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6, 3))
    if history.empty:
        ax.text(0.5, 0.5, "No scan history", ha="center")
    else:
        sns.countplot(data=history, x="level", ax=ax)
    ax.set_title("Threat distribution")
    fig.tight_layout()
    return fig


def score_distribution(history: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6, 3))
    if history.empty:
        ax.text(0.5, 0.5, "No scan history", ha="center")
    else:
        sns.histplot(history["score"], bins=10, ax=ax)
    ax.set_title("Risk score distribution")
    fig.tight_layout()
    return fig


def model_metrics():
    path = ROOT / "models" / "url_metrics.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def feature_importance():
    path = ROOT / "models" / "url_model.joblib"
    fig, ax = plt.subplots(figsize=(7, 4))
    if not path.exists():
        ax.text(0.5, 0.5, "Train URL model to view feature importance", ha="center")
    else:
        model = joblib.load(path)
        importances = model.named_steps["classifier"].feature_importances_
        order = sorted(range(len(importances)), key=lambda index: importances[index], reverse=True)
        ax.barh(
            [FEATURE_NAMES[index] for index in order],
            [importances[index] for index in order],
        )
        ax.invert_yaxis()
    ax.set_title("URL feature importance")
    fig.tight_layout()
    return fig
