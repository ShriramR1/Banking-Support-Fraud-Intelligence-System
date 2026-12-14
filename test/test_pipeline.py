
import pytest

from src.data_loader import normalise_query
from src.nlp import analyse_sentiment, extract_entities
from src.pipeline import SupportPipeline
from src.rag import chunk_policy
from src.risk import assess_risk
from src.data_loader import load_policy_text


@pytest.fixture(scope="module")
def pipe():
    return SupportPipeline.load()


def test_normalise_masks_amounts():
    assert "<amt>" in normalise_query("I see ₹10,000 debited")


def test_entity_extraction():
    e = extract_entities("Someone asked for my OTP and ₹1.5 lakh was debited")
    assert e["amount_inr"] == 150_000 and "otp_phishing" in e["signals"]


def test_sentiment_urgent():
    assert analyse_sentiment("Please block my card immediately!")["urgency"] >= 0.3


def test_policy_chunking_covers_all_docs():
    for name, text in load_policy_text().items():
        assert len(chunk_policy(name, text)) >= 5


def test_fraud_query_is_high_risk_with_block_action(pipe):
    res = pipe.handle("I see a transaction of ₹10,000 I didn't make")
    assert res["intent"] == "Fraud" and res["risk"]["level"] == "High"
    assert any("Block card" in a["action"] for a in res["actions"])


def test_fraud_never_low_risk():
    risk = assess_risk("Fraud", {"label": "Neutral", "urgency": 0}, {"amount_inr": 100, "signals": []})
    assert risk["level"] != "Low"


@pytest.mark.parametrize("query,intent", [("My video KYC keeps failing", "KYC"),
                                          ("Why was my loan rejected?", "Loan"),
                                          ("I cannot log in to net banking", "Account Access")])
def test_intents(pipe, query, intent):
    assert pipe.handle(query)["intent"] == intent


def test_ungrounded_query_escalates(pipe):
    res = pipe.handle("xyzzy foo bar")
    assert not res["grounded"] and "human agent" in res["response"]


def test_response_never_requests_secrets(pipe):
    text = pipe.handle("Someone asked for my OTP and took ₹5,000")["response"].lower()
    assert "never ask for your otp" in text


def test_empty_query_rejected(pipe):
    with pytest.raises(ValueError):
        pipe.handle("   ")
