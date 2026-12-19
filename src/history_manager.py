from __future__ import annotations

import pandas as pd

from src.config import HISTORY_PATH


def append_scan(kind: str, input_value: str, score: float, level: str) -> None:
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    row = pd.DataFrame([{
        "timestamp": pd.Timestamp.now(tz="UTC").isoformat(),
        "kind": kind,
        "input": input_value[:500],
        "score": score,
        "level": level,
    }])
    if HISTORY_PATH.exists():
        row.to_csv(HISTORY_PATH, mode="a", header=False, index=False)
    else:
        row.to_csv(HISTORY_PATH, index=False)


def read_history() -> pd.DataFrame:
    if not HISTORY_PATH.exists():
        return pd.DataFrame(columns=["timestamp", "kind", "input", "score", "level"])
    return pd.read_csv(HISTORY_PATH)
