import re

import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src import config
from src.data_loader import normalise_query


class IntentClassifier:
    """TF-IDF (word + char n-grams) with logistic regression over Fraud/Loan/KYC/Account Access/General."""

    def __init__(self):
        self.word_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
        self.char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2)
        self.model = LogisticRegression(C=10, max_iter=2000, class_weight="balanced")

    def _features(self, texts, fit=False):
        clean = [normalise_query(t) for t in texts]
        if fit:
            return hstack([self.word_vec.fit_transform(clean), self.char_vec.fit_transform(clean)]).tocsr()
        return hstack([self.word_vec.transform(clean), self.char_vec.transform(clean)]).tocsr()

    def fit(self, texts, labels):
        self.model.fit(self._features(texts, fit=True), labels)
        return self

    def predict_proba(self, text: str) -> dict:
        probs = self.model.predict_proba(self._features([text]))[0]
        return dict(zip(self.model.classes_, probs.astype(float)))

    def predict(self, texts) -> np.ndarray:
        return self.model.predict(self._features(list(texts)))

    def classify(self, text: str, min_confidence: float = 0.35):
        """Return (intent, confidence, all_probabilities); low confidence falls back to General."""
        probs = self.predict_proba(text)
        intent, conf = max(probs.items(), key=lambda kv: kv[1])
        return (intent if conf >= min_confidence else "General"), conf, probs

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)


# ---- Sentiment / urgency (lexicon rules) ---------------------------------------------------
# The provided ticket sentiments are not predictable from the text (identical wording appears with
# every sentiment label), so a trained classifier would only learn noise. Transparent rules instead.
_LEXICON = {
    "Angry": ["angry", "furious", "unacceptable", "ridiculous", "worst", "useless", "fed up", "outrage",
              "scam", "cheated", "pathetic", "disgusting", "terrible service"],
    "Frustrated": ["again", "still", "keeps", "keep ", "nobody", "no response", "waiting", "third time",
                   "yet again", "not resolved", "no one", "delayed", "pending"],
    "Urgent": ["urgent", "immediately", "asap", "right now", "emergency", "at once", "quickly", "hurry",
               "block my card", "please block", "stolen", "hacked", "someone withdrew", "gone"],
    "Anxious": ["worried", "worrying", "scared", "afraid", "anxious", "panic", "not safe", "is my account safe",
                "concerned", "nervous"],
    "Confused": ["confused", "don't understand", "do not understand", "not sure", "what does", "how do i",
                 "how can i", "why is", "why was", "which "],
}
_WEIGHTS = {"Angry": 1.0, "Urgent": 0.9, "Anxious": 0.7, "Frustrated": 0.6, "Confused": 0.3}


def analyse_sentiment(text: str) -> dict:
    """Return {'label', 'urgency' (0-1), 'matched'} using keyword rules plus emphasis cues."""
    lower = text.lower()
    hits = {label: [w for w in words if w in lower] for label, words in _LEXICON.items()}
    scores = {label: len(found) * _WEIGHTS[label] for label, found in hits.items() if found}
    exclaim = text.count("!") + sum(1 for w in text.split() if len(w) > 2 and w.isupper())
    urgency = min(1.0, sum(scores.values()) * 0.35 + 0.1 * min(exclaim, 3))
    label = max(scores, key=scores.get) if scores else "Neutral"
    return {"label": label, "urgency": round(float(urgency), 2),
            "matched": sorted({w for found in hits.values() for w in found})}


# ---- Entity extraction -----------------------------------------------------------------------
_AMOUNT_RE = re.compile(r"(?:₹|rs\.?|inr)\s?(\d[\d,]*(?:\.\d+)?)(?:\s?(k|lakh|lac|l))?", re.I)
_SIGNALS = {
    "otp_phishing": r"\botp\b|phishing|link|vishing|called|caller|cvv|\bpin\b",
    "sim_swap": r"sim swap|sim card|network (?:suddenly )?(?:lost|gone)|lost network",
    "international": r"abroad|international|dubai|singapore|london|new york|kuala lumpur|foreign|not left",
    "multiple_txn": r"multiple|several|many small|repeated|series of",
    "account_takeover": r"hacked|account takeover|someone logged|unauthori[sz]ed login|password changed",
    "lost_card": r"lost (?:my )?card|stolen|card (?:was )?(?:cloned|stolen)",
}


def extract_entities(text: str) -> dict:
    """Pull the rupee amount and fraud-relevant signals out of free text."""
    amount = None
    match = _AMOUNT_RE.search(text)
    if match:
        amount = float(match.group(1).replace(",", ""))
        unit = (match.group(2) or "").lower()
        amount *= {"k": 1_000, "lakh": 100_000, "lac": 100_000, "l": 100_000}.get(unit, 1)
    signals = [name for name, pattern in _SIGNALS.items() if re.search(pattern, text, re.I)]
    return {"amount_inr": amount, "signals": signals}
