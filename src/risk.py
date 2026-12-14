import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src import config
from src.data_loader import normalise_query


class TextRiskClassifier:
    """ML risk model trained on historical ticket risk labels (query text + intent)."""

    def __init__(self):
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        self.model = LogisticRegression(C=10, max_iter=2000, class_weight="balanced")

    @staticmethod
    def _prep(texts, intents):
        return [f"{normalise_query(t)} intent_{i.replace(' ', '_').lower()}" for t, i in zip(texts, intents)]

    def fit(self, texts, intents, labels):
        self.model.fit(self.vec.fit_transform(self._prep(texts, intents)), labels)
        return self

    def predict_proba(self, text, intent) -> dict:
        probs = self.model.predict_proba(self.vec.transform(self._prep([text], [intent])))[0]
        return dict(zip(self.model.classes_, map(float, probs)))

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)


def _bump(level: str, steps: int = 1) -> str:
    return config.RISK_LEVELS[min(config.RISK_ORDER[level] + steps, 2)]


def assess_risk(intent, sentiment, entities, text_risk_probs=None, txn_fraud_prob=None, retrieved_risk=None) -> dict:
    """Combine rules (Fraud Handling Policy §5) with ML signals. Errs on the side of escalation.

    Returns {'level', 'score' (0-100), 'reasons': [...]}.
    """
    score, reasons = {"Fraud": 45, "Loan": 15, "KYC": 20, "Account Access": 12, "General": 3}[intent], []
    if intent == "Fraud":
        reasons.append("Query classified as fraud / unauthorized activity")
    amount = entities.get("amount_inr")
    if amount and intent == "Fraud":
        if amount > 50_000:
            score += 30; reasons.append(f"Amount ₹{amount:,.0f} exceeds ₹50,000 (policy §5: High risk)")
        elif amount >= 10_000:
            score += 15; reasons.append(f"Amount ₹{amount:,.0f} is in the ₹10,000–50,000 band (policy §5: Medium+)")
    signal_weights = {"otp_phishing": 20, "sim_swap": 30, "international": 20, "multiple_txn": 15,
                      "account_takeover": 25, "lost_card": 15}
    for signal in entities.get("signals", []):
        if intent in ("Fraud", "Account Access"):
            score += signal_weights[signal]; reasons.append(f"Signal detected: {signal.replace('_', ' ')}")
    if sentiment["urgency"] >= 0.6:
        score += 8; reasons.append(f"High customer urgency ({sentiment['label']})")
    if txn_fraud_prob is not None:
        score += int(txn_fraud_prob * 30)
        reasons.append(f"Transaction fraud model probability {txn_fraud_prob:.0%}")
    if text_risk_probs:
        ml_level = max(text_risk_probs, key=text_risk_probs.get)
        if ml_level == "High" and text_risk_probs["High"] >= 0.5:
            score += 10; reasons.append(f"Similar historical tickets were High risk (ML {text_risk_probs['High']:.0%})")
    score = max(0, min(100, score))
    level = "High" if score >= 65 else "Medium" if score >= 35 else "Low"
    if intent == "Fraud" and level == "Low":  # never auto-rank fraud allegations as low
        level = "Medium"; reasons.append("Fraud allegations are floored at Medium for human review")
    return {"level": level, "score": score, "reasons": reasons}
