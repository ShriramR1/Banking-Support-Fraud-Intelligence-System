
import argparse

from src import config
from src.data_loader import load_synthetic, load_tickets
from src.database import build_database
from src.fraud_model import FraudModel
from src.nlp import IntentClassifier
from src.pipeline import ARTIFACTS
from src.rag import KnowledgeBase
from src.risk import TextRiskClassifier
from src.synthetic import generate_synthetic_queries
from src.data_loader import load_qa_pairs, load_transactions


def main(backend: str, skip_eval: bool) -> None:
    config.ARTIFACT_DIR.mkdir(exist_ok=True)
    generate_synthetic_queries().to_csv(config.SYNTHETIC_CSV, index=False)
    build_database()
    print("[1/5] SQLite database built")

    tickets, qa, syn = load_tickets(), load_qa_pairs(), load_synthetic()
    texts = list(tickets.query_text) + list(syn.query_text) + list(qa.question)
    labels = list(tickets.intent) + list(syn.intent) + list(qa.intent)
    IntentClassifier().fit(texts, labels).save(config.ARTIFACT_DIR / ARTIFACTS["intent"])
    print(f"[2/5] Intent classifier trained on {len(texts)} queries")

    TextRiskClassifier().fit(tickets.query_text, tickets.intent, tickets.risk_level).save(
        config.ARTIFACT_DIR / ARTIFACTS["risk"])
    print("[3/5] Text risk model trained")

    FraudModel.train(load_transactions()).save(config.ARTIFACT_DIR / ARTIFACTS["fraud"])
    print("[4/5] Fraud model trained")

    kb = KnowledgeBase.build(backend)
    kb.save(config.ARTIFACT_DIR / ARTIFACTS["kb"])
    print(f"[5/5] FAISS knowledge base built ({kb.embedder.name}): "
          f"{ {k: len(v.records) for k, v in kb.stores.items()} }")
    if not skip_eval:
        from evaluate import run_evaluation
        run_evaluation()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default=config.EMBEDDING_BACKEND, choices=["auto", "tfidf", "sbert"])
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()
    main(args.backend, args.skip_eval)
