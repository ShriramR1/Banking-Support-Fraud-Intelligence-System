import time

from src import config
from src.actions import suggest_actions
from src.data_loader import load_transactions
from src.fraud_model import FraudModel
from src.generator import ExtractiveGenerator, LLMGenerator
from src.nlp import IntentClassifier, analyse_sentiment, extract_entities
from src.rag import KnowledgeBase
from src.risk import TextRiskClassifier, assess_risk

ARTIFACTS = {"intent": "intent_model.joblib", "risk": "risk_model.joblib",
             "fraud": "fraud_model.joblib", "kb": "knowledge_base.pkl"}


class SupportPipeline:
    def __init__(self, intent_clf, risk_clf, fraud_model, kb, use_llm: bool = False):
        self.intent_clf, self.risk_clf, self.fraud_model, self.kb = intent_clf, risk_clf, fraud_model, kb
        extractive = ExtractiveGenerator(kb.embedder.grounding)
        self.generator = LLMGenerator(extractive) if use_llm and LLMGenerator.available() else extractive

    @classmethod
    def load(cls, use_llm: bool = False):
        paths = {k: config.ARTIFACT_DIR / v for k, v in ARTIFACTS.items()}
        missing = [str(p.name) for p in paths.values() if not p.exists()]
        if missing:
            raise FileNotFoundError(f"Missing artifacts {missing}. Run `python train.py` first.")
        return cls(IntentClassifier.load(paths["intent"]), TextRiskClassifier.load(paths["risk"]),
                   FraudModel.load(paths["fraud"]), KnowledgeBase.load(paths["kb"]), use_llm)

    def handle(self, query: str, transaction: dict | None = None, exclude_qa_id: str | None = None) -> dict:
        """Process one customer message and return every artefact the UI / evaluator needs."""
        started = time.perf_counter()
        query = (query or "").strip()
        if not query:
            raise ValueError("Query must not be empty")
        intent, confidence, probs = self.intent_clf.classify(query)
        sentiment, entities = analyse_sentiment(query), extract_entities(query)
        retrieved = self.kb.retrieve(query, intent, exclude_qa_id=exclude_qa_id)

        pattern = None
        if entities["amount_inr"]:
            pattern = self.fraud_model.amount_pattern(entities["amount_inr"])
        txn_score = self.fraud_model.score(transaction) if transaction else None
        text_risk = self.risk_clf.predict_proba(query, intent)
        risk = assess_risk(intent, sentiment, entities, text_risk,
                           txn_fraud_prob=txn_score["combined_risk"] if txn_score else None)

        qa_hint = None
        top_qa = retrieved["qa"][0] if retrieved["qa"] else None
        if top_qa and top_qa["score"] >= self.kb.embedder.grounding["qa"] and top_qa["intent"] == intent:
            qa_hint = top_qa["suggested_action"]
        actions = suggest_actions(intent, risk, entities, qa_hint)

        reply = self.generator.generate(query=query, intent=intent, sentiment=sentiment, entities=entities,
                                        retrieved=retrieved, risk=risk)
        if not reply["grounded"]:
            actions.insert(0, {"action": "Route to a human agent (no grounded answer found)", "priority": "High",
                               "reason": "Retrieval confidence below threshold"})
        return {"query": query, "intent": intent, "intent_confidence": round(confidence, 3),
                "intent_probabilities": probs, "sentiment": sentiment, "entities": entities,
                "retrieved": retrieved, "amount_pattern": pattern, "transaction_score": txn_score,
                "risk": risk, "text_risk_probabilities": text_risk, "actions": actions,
                "response": reply["text"], "grounded": reply["grounded"], "sources": reply["sources"],
                "generator": reply["generator"], "latency_ms": round((time.perf_counter() - started) * 1000, 1)}


def sample_transactions(n: int = 50):
    """A few real historical transactions for the demo UI."""
    return load_transactions().sample(n, random_state=config.SEED)
