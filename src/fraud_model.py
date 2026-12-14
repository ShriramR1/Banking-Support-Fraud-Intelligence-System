import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config

FLAGS = ["is_international", "geo_anomaly_flag", "high_amount_flag", "velocity_flag"]
FEATURE_SETS = {
    "behavioural": (["log_amount", "hour_of_day", "is_night"], ["transaction_type", "day_of_week"]),
    "with_location": (["log_amount", "hour_of_day", "is_night"],
                      ["transaction_type", "day_of_week", "city", "merchant_category"]),
    "with_flags": (["log_amount", "hour_of_day", "is_night"] + FLAGS,
                   ["transaction_type", "day_of_week", "city", "merchant_category"]),
}
DOMESTIC_CITIES = {"Delhi", "Ahmedabad", "Bangalore", "Kolkata", "Chennai", "Pune", "Mumbai", "Hyderabad"}
RISKY_MERCHANTS = {"Unknown", "Crypto", "International", "Digital"}


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["log_amount"] = np.log1p(out["amount_inr"])
    out["is_night"] = out["hour_of_day"].between(0, 5).astype(int)
    for col in FLAGS:
        if col in out:
            out[col] = out[col].map(lambda v: int(v == "Yes") if isinstance(v, str) else int(v))
    return out


def build_pipeline(feature_set: str = "behavioural") -> Pipeline:
    numeric, categorical = FEATURE_SETS[feature_set]
    pre = ColumnTransformer([("num", StandardScaler(), numeric),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)])
    clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample",
                                 random_state=config.SEED, n_jobs=-1)
    return Pipeline([("pre", pre), ("clf", clf)])


def cross_validated_metrics(df: pd.DataFrame, feature_set: str = "behavioural") -> dict:
    data, (numeric, categorical) = engineer(df), FEATURE_SETS[feature_set]
    cv = StratifiedKFold(5, shuffle=True, random_state=config.SEED)
    scores = cross_validate(build_pipeline(feature_set), data[numeric + categorical], data["fraud_label"], cv=cv,
                            scoring=["roc_auc", "average_precision", "precision", "recall", "f1"])
    return {k.replace("test_", ""): round(float(v.mean()), 4) for k, v in scores.items() if k.startswith("test_")}


def rule_flags(txn: dict) -> list:
    """Auditable location / merchant / behaviour rules (complement to the ML score)."""
    flags = []
    if txn.get("city") and txn["city"] not in DOMESTIC_CITIES:
        flags.append("Transaction location is outside the customer's domestic footprint / unknown")
    if txn.get("merchant_category") in RISKY_MERCHANTS:
        flags.append(f"High-risk merchant category: {txn['merchant_category']}")
    if txn.get("amount_inr", 0) > 50_000:
        flags.append("Amount above ₹50,000 (Fraud Policy §5 High-risk threshold)")
    if 0 <= txn.get("hour_of_day", 12) <= 5:
        flags.append("Off-hours transaction (00:00–05:59)")
    return flags


class FraudModel:
    """Wrapper that scores one transaction dict at a time."""

    def __init__(self, pipeline: Pipeline, reference: pd.DataFrame):
        self.pipeline = pipeline
        self.reference = reference  # historical transactions for pattern lookups

    @classmethod
    def train(cls, df: pd.DataFrame):
        data, (numeric, categorical) = engineer(df), FEATURE_SETS["behavioural"]
        pipe = build_pipeline("behavioural").fit(data[numeric + categorical], data["fraud_label"])
        return cls(pipe, df)

    def predict_proba(self, txn: dict) -> float:
        """ML fraud probability from behavioural features only (see module docstring)."""
        numeric, categorical = FEATURE_SETS["behavioural"]
        row = engineer(pd.DataFrame([{**{"day_of_week": "Monday", "transaction_type": "UPI", "hour_of_day": 12,
                                         "amount_inr": 1000.0}, **txn}]))
        return float(self.pipeline.predict_proba(row[numeric + categorical])[0, 1])

    def score(self, txn: dict) -> dict:
        """ML probability + rule flags -> combined transaction risk in [0,1]."""
        prob, flags = self.predict_proba(txn), rule_flags(txn)
        combined = min(1.0, max(prob, 0.0) + 0.15 * len(flags))
        return {"ml_probability": round(prob, 3), "rule_flags": flags, "combined_risk": round(combined, 3)}

    def feature_importance(self, top: int = 10) -> pd.DataFrame:
        names = self.pipeline.named_steps["pre"].get_feature_names_out()
        imp = self.pipeline.named_steps["clf"].feature_importances_
        return pd.DataFrame({"feature": names, "importance": imp}).sort_values("importance", ascending=False).head(top)

    def amount_pattern(self, amount: float, tolerance: float = 0.25) -> dict:
        """Historical transactions within +/-tolerance of the amount: how many, and what fraction were fraud."""
        ref = self.reference
        near = ref[ref.amount_inr.between(amount * (1 - tolerance), amount * (1 + tolerance))]
        reasons = near[near.fraud_label == 1].fraud_reason.value_counts().head(3).to_dict()
        return {"similar_count": int(len(near)), "fraud_rate": round(float(near.fraud_label.mean()), 3) if len(near) else None,
                "top_fraud_reasons": reasons, "amount_percentile": round(float((ref.amount_inr < amount).mean()) * 100, 1)}

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)
