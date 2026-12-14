# AI-Driven Banking Assistance & Fraud Detection Intelligence Platform (NLP + RAG)

Interprets customer messages, fetches relevant policies / previous tickets / QA examples from a FAISS index, prepares a context-based response, evaluates potential risks, and suggests appropriate next steps for human agents. Includes a Streamlit interface.

```text
Customer query → Intent + Sentiment + Entities → FAISS search (policies, tickets, QA)
              → Context-based response generator → Risk evaluator (rules + ML + txn model) → Action module → Streamlit
```

## Getting Started

```bash
pip install -r requirements.txt
python train.py --backend tfidf   # creates SQLite database, models, FAISS index, evaluation metrics (≈ 30 s)
streamlit run app.py
python -m pytest -q
```

Optional enhancements: Install `sentence-transformers` and execute `python train.py --backend sbert` to enable semantic vector embeddings;

Install `anthropic`, configure `ANTHROPIC_API_KEY`, and enable the sidebar option for LLM-generated responses (automatic fallback is available).

## Project Structure

| File / Directory | Description |
|---|---|
| `src/data_loader.py` | imports tickets / transactions / QA / policies, conceals monetary values & dates |
| `src/synthetic.py` | generated fraud examples + customer questions including a `General` category |
| `src/database.py` | structured SQLite database, indexes, parameterised + paginated retrieval, activity log |
| `src/nlp.py` | intent prediction (TF-IDF word+char + LogReg), rule-based sentiment/priority, entity identification |
| `src/embeddings.py`, `src/rag.py` | configurable embedder (TF-IDF / sentence-transformers), policy segmentation, FAISS databases, intent-based retrieval |
| `src/fraud_model.py` | transaction fraud predictor (RandomForest) + explainable rule indicators + amount trends |
| `src/risk.py`, `src/actions.py` | High/Medium/Low assessment (policy §5 limits) and recommended actions |
| `src/generator.py` | extractive context-based generator (offline) + optional Claude generator |
| `src/pipeline.py`, `train.py`, `evaluate.py`, `app.py` | workflow management, model training, evaluation results, dashboard |

## Performance Results (TF-IDF backend, `artifacts/metrics.json`)

| Evaluation | Result |
|---|---|
| Intent prediction accuracy, 20 independent QA questions | 95% (1 incorrect: "How long does fraud investigation take?") |
| Intent prediction accuracy, template-based grouped 5-fold CV on tickets | 95% |
| Policy search hit@3 against `policy_ref` (leave-one-out) | 71% (17 questions) |
| Generated response vs. reference answer, token F1 / grounded percentage | 0.16 / 70% (QA record hidden, making evaluation strict) |
| Complete risk assessment accuracy on QA | 80% |
| Fraud classifier, behavioural attributes, 5-fold CV | ROC-AUC 0.986, F1 0.947, precision 0.99, recall 0.91 |

## Dataset Limitations (Review Before Demonstration)

1. **Ticket records follow predefined templates**: 10 variations per category repeated 5 times, meaning a random split produces approximately 100% accuracy. Evaluation therefore separates records by template and additionally validates against independent QA examples.

2. **Transaction records contain target leakage**: `geo_anomaly_flag` and `is_international` match `fraud_label`, every fraudulent transaction belongs to international/"Unknown" locations, and `fraud_reason` is available exclusively for fraudulent records. Models using geographical information, merchants, or flags achieve 1.00 accuracy (included in the metrics for clarity). The deployed ML classifier uses behavioural attributes exclusively; geographical and merchant-related risks are handled through predefined rules (`rule_flags`).

3. **Sentiment annotations contain inconsistencies**: Identical message wording occurs across different sentiment categories, so sentiment classification relies on transparent dictionary-based rules.

4. The 20 QA examples represent the only completely independent evaluation dataset; consider all reported measurements indicative rather than production-ready.

## Features Not Yet Validated

The `sbert` embedding implementation and Claude `LLMGenerator` were developed but not executed in my testing environment (model download / API key unavailable). Both include automatic fallback mechanisms; verify their functionality locally. Streamlit was tested using `AppTest`, but not through an actual browser session.

## Demonstration Steps

1. Select *"I see a transaction of ₹10,000 I didn't make"* → Fraud classification, **High** risk, "Block card / escalate" recommendations, and referenced sources.

2. Choose the OTP/₹64,000 example → risk score 100/100, immediate recommended actions, and security notification.

3. Enter *"What are your branch timings?"* → no supported response found, securely forwarded to a human agent.

4. Open the *Fraud Analyzer* section → evaluate a Dubai / Crypto / 2 AM transaction. Open *Ticket Explorer* → browse paginated records using SQL queries.