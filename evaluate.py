"""Evaluation: intent accuracy, retrieval relevance, response quality, risk and fraud-model metrics."""
import json
import re

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GroupKFold

from src import config
from src.data_loader import load_qa_pairs, load_synthetic, load_tickets, load_transactions
from src.fraud_model import FEATURE_SETS, cross_validated_metrics
from src.nlp import IntentClassifier
from src.pipeline import SupportPipeline

_DOC = {"Fraud Handling Policy": "Fraud Handling Policy", "KYC Policy": "KYC Policy",
        "Loan Processing Policy": "Loan Processing Policy"}


def token_f1(pred: str, gold: str) -> float:
    tok = lambda s: re.findall(r"[a-z0-9₹]+", s.lower())  # noqa: E731
    p, g = tok(pred), tok(gold)
    common = sum(min(p.count(w), g.count(w)) for w in set(p))
    if not common:
        return 0.0
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec)


def policy_ref_sections(ref: str):
    """'Fraud Handling Policy §3.2, §6' -> ('Fraud Handling Policy', {'3','6'}); None if not a known doc."""
    for prefix, source in _DOC.items():
        if ref.startswith(prefix):
            return source, {m.split(".")[0] for m in re.findall(r"§(\d+(?:\.\d+)?)", ref)}
    return None


def evaluate_intent(tickets, qa, syn) -> dict:
    # (a) group-aware CV: tickets sharing a wording template never straddle train/test
    accs = []
    for tr, te in GroupKFold(5).split(tickets, groups=tickets.template):
        clf = IntentClassifier().fit(list(tickets.query_text.iloc[tr]) + list(syn.query_text),
                                     list(tickets.intent.iloc[tr]) + list(syn.intent))
        accs.append(accuracy_score(tickets.intent.iloc[te], clf.predict(tickets.query_text.iloc[te])))
    # (b) fully held-out: train on tickets+synthetic, test on the 20 independent QA questions
    clf = IntentClassifier().fit(list(tickets.query_text) + list(syn.query_text), list(tickets.intent) + list(syn.intent))
    pred = clf.predict(qa.question)
    return {"ticket_group_cv_accuracy": round(float(np.mean(accs)), 4),
            "qa_holdout_accuracy": round(float(accuracy_score(qa.intent, pred)), 4),
            "qa_holdout_macro_f1": round(float(f1_score(qa.intent, pred, average="macro")), 4),
            "qa_holdout_errors": [{"q": q, "true": t, "pred": p} for q, t, p in zip(qa.question, qa.intent, pred) if t != p]}, clf


def run_evaluation() -> dict:
    tickets, qa, syn = load_tickets(), load_qa_pairs(), load_synthetic()
    pipe = SupportPipeline.load()
    intent_metrics, holdout_clf = evaluate_intent(tickets, qa, syn)
    pipe.intent_clf = holdout_clf  # evaluate the pipeline with a model that never saw the QA questions

    hits, top1_scores, qa_intent_ok, f1s, grounded, risk_ok, intent_ok, cos = [], [], [], [], [], [], [], []
    for r in qa.itertuples():
        res = pipe.handle(r.question, exclude_qa_id=r.id)  # leave-one-out: its own QA entry is hidden
        ref = policy_ref_sections(r.policy_ref)
        if ref:
            source, sections = ref
            hits.append(any(p["source"] == source and p["section"] in sections for p in res["retrieved"]["policy"]))
        top1_scores.append(res["retrieved"]["policy"][0]["score"])
        if res["retrieved"]["qa"]:
            qa_intent_ok.append(res["retrieved"]["qa"][0]["intent"] == r.intent)
        f1s.append(token_f1(res["response"], r.answer))
        emb = pipe.kb.embedder.encode([res["response"], r.answer])
        cos.append(float(emb[0] @ emb[1]))
        grounded.append(res["grounded"])
        risk_ok.append(res["risk"]["level"] == r.risk_level)
        intent_ok.append(res["intent"] == r.intent)

    txns = load_transactions()
    fraud = {fs: cross_validated_metrics(txns, fs) for fs in FEATURE_SETS}
    metrics = {
        "embedding_backend": pipe.kb.embedder.name,
        "intent": intent_metrics,
        "retrieval": {"policy_hit_at_3": round(float(np.mean(hits)), 4), "policy_hit_questions": len(hits),
                      "mean_top1_policy_similarity": round(float(np.mean(top1_scores)), 4),
                      "similar_qa_intent_match_at_1": round(float(np.mean(qa_intent_ok)), 4)},
        "response_vs_gold_answers": {"mean_token_f1": round(float(np.mean(f1s)), 4),
                                     "mean_embedding_cosine": round(float(np.mean(cos)), 4),
                                     "grounded_rate": round(float(np.mean(grounded)), 4),
                                     "note": "QA entry hidden from the knowledge base (leave-one-out)"},
        "end_to_end_on_qa": {"intent_accuracy": round(float(np.mean(intent_ok)), 4),
                             "risk_accuracy": round(float(np.mean(risk_ok)), 4)},
        "fraud_model_5fold_cv": fraud,
        "fraud_data_caveat": ("city/merchant/flags perfectly encode the label in the synthetic data, so only the "
                              "'behavioural' feature set is an honest estimate."),
    }
    (config.ARTIFACT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in metrics.items() if k != "fraud_data_caveat"}, indent=2, ensure_ascii=False))
    return metrics


if __name__ == "__main__":
    run_evaluation()
