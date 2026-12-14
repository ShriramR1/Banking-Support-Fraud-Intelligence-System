import json
import re

import pandas as pd

from src import config


def normalise_query(text: str) -> str:
    """Mask amounts, dates and ids so templates (and models) generalise across values."""
    text = re.sub(r"\d{1,2}-[A-Za-z]{3}-\d{4}", " <DATE> ", text)
    text = re.sub(r"[₹]\s?\d[\d,]*(\.\d+)?|\b(rs\.?|inr)\s?\d[\d,]*", " <AMT> ", text, flags=re.I)
    text = re.sub(r"#\w+", " <REF> ", text)
    text = re.sub(r"\d+", " <NUM> ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def load_tickets() -> pd.DataFrame:
    df = pd.read_csv(config.TICKETS_CSV)
    df["intent"] = df["category"].map(config.CATEGORY_TO_INTENT)
    df["template"] = df["query_text"].map(normalise_query)  # grouping key for leakage-free CV
    return df


def load_transactions() -> pd.DataFrame:
    df = pd.read_csv(config.TRANSACTIONS_CSV, parse_dates=["timestamp"])
    return df


def load_qa_pairs() -> pd.DataFrame:
    with open(config.QA_JSON, encoding="utf-8") as handle:
        df = pd.DataFrame(json.load(handle))
    df["intent"] = df["category"].map(config.CATEGORY_TO_INTENT)
    return df


def load_synthetic() -> pd.DataFrame:
    if not config.SYNTHETIC_CSV.exists():
        from src.synthetic import generate_synthetic_queries
        generate_synthetic_queries().to_csv(config.SYNTHETIC_CSV, index=False)
    return pd.read_csv(config.SYNTHETIC_CSV)


def load_policy_text() -> dict:
    return {config.POLICY_FILES[name]: (config.DATA_DIR / name).read_text(encoding="utf-8")
            for name in config.POLICY_FILES}
