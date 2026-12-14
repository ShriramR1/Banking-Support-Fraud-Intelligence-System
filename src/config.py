from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = ROOT / "artifacts"
DB_PATH = ARTIFACT_DIR / "banking.db"

TICKETS_CSV = DATA_DIR / "01_support_tickets.csv"
TRANSACTIONS_CSV = DATA_DIR / "02_transactions.csv"
QA_JSON = DATA_DIR / "04_qa_pairs.json"
SYNTHETIC_CSV = DATA_DIR / "synthetic_queries.csv"
POLICY_FILES = {
    "fraud_handling_policy.txt": "Fraud Handling Policy",
    "kyc_policy.txt": "KYC Policy",
    "loan_processing_policy.txt": "Loan Processing Policy",
    "refund_dispute_policy.txt": "Refund & Dispute Policy",
}

INTENTS = ["Fraud", "Loan", "KYC", "Account Access", "General"]
CATEGORY_TO_INTENT = {
    "Fraud/Unauthorized": "Fraud", "Fraud": "Fraud", "Loan": "Loan",
    "KYC": "KYC", "Account Access": "Account Access", "General": "General",
}
# Which policy documents are most relevant to each intent (soft boost in retrieval).
INTENT_POLICY_PREFERENCE = {
    "Fraud": ["Fraud Handling Policy", "Refund & Dispute Policy"],
    "Loan": ["Loan Processing Policy"],
    "KYC": ["KYC Policy"],
    "Account Access": ["KYC Policy", "Refund & Dispute Policy"],
    "General": [],
}
RISK_LEVELS = ["Low", "Medium", "High"]
RISK_ORDER = {"Low": 0, "Medium": 1, "High": 2}

SEED = 42
TOP_K_POLICY, TOP_K_TICKETS, TOP_K_QA = 3, 3, 2
# Below this cosine similarity the system admits it lacks grounding and escalates.
MIN_GROUNDING_SCORE = 0.20
INTENT_BOOST = 0.05

# Optional LLM backend (falls back to the offline extractive generator if unavailable).
LLM_MODEL = os.environ.get("LLM_MODEL", "claude-sonnet-5-5")
EMBEDDING_BACKEND = os.environ.get("EMBEDDING_BACKEND", "auto")  # auto | tfidf | sbert
SBERT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
