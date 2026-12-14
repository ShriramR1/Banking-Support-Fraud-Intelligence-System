import sqlite3
from contextlib import contextmanager

import pandas as pd

from src import config
from src.data_loader import load_tickets, load_transactions

SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (customer_id TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS agents (agent_id INTEGER PRIMARY KEY AUTOINCREMENT, agent_name TEXT UNIQUE NOT NULL);
CREATE TABLE IF NOT EXISTS tickets (
    ticket_id TEXT PRIMARY KEY, customer_id TEXT NOT NULL REFERENCES customers(customer_id),
    agent_id INTEGER REFERENCES agents(agent_id), date_created TEXT, channel TEXT, category TEXT,
    sub_category TEXT, query_text TEXT, sentiment TEXT, risk_level TEXT, resolution_text TEXT,
    resolution_time_minutes INTEGER, customer_satisfaction INTEGER, escalated INTEGER);
CREATE TABLE IF NOT EXISTS accounts (account_id TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS transactions (
    transaction_id TEXT PRIMARY KEY, account_id TEXT NOT NULL REFERENCES accounts(account_id),
    timestamp TEXT, amount_inr REAL, merchant_name TEXT, merchant_category TEXT, transaction_type TEXT,
    city TEXT, hour_of_day INTEGER, day_of_week TEXT, is_international INTEGER, velocity_flag INTEGER,
    geo_anomaly_flag INTEGER, high_amount_flag INTEGER, fraud_label INTEGER, fraud_reason TEXT);
CREATE TABLE IF NOT EXISTS query_log (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    query_text TEXT, intent TEXT, sentiment TEXT, risk_level TEXT, risk_score REAL,
    suggested_actions TEXT, response_text TEXT, latency_ms REAL, agent_decision TEXT);
CREATE INDEX IF NOT EXISTS idx_tickets_category ON tickets(category);
CREATE INDEX IF NOT EXISTS idx_tickets_risk ON tickets(risk_level);
CREATE INDEX IF NOT EXISTS idx_tickets_customer ON tickets(customer_id);
CREATE INDEX IF NOT EXISTS idx_txn_account ON transactions(account_id);
CREATE INDEX IF NOT EXISTS idx_txn_fraud ON transactions(fraud_label);
CREATE INDEX IF NOT EXISTS idx_txn_amount ON transactions(amount_inr);
CREATE INDEX IF NOT EXISTS idx_log_created ON query_log(created_at);
"""


@contextmanager
def connect(db_path=config.DB_PATH):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except sqlite3.Error:
        conn.rollback()
        raise
    finally:
        conn.close()


def build_database(db_path=config.DB_PATH) -> None:
    """(Re)create the database from the raw CSV files."""
    config.ARTIFACT_DIR.mkdir(exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    tickets, txns = load_tickets(), load_transactions()
    with connect(db_path) as conn:
        conn.executescript(SCHEMA)
        conn.executemany("INSERT OR IGNORE INTO customers VALUES (?)", [(c,) for c in tickets.customer_id.unique()])
        conn.executemany("INSERT OR IGNORE INTO agents(agent_name) VALUES (?)", [(a,) for a in tickets.resolved_by.unique()])
        agent_ids = {r["agent_name"]: r["agent_id"] for r in conn.execute("SELECT * FROM agents")}
        rows = [(r.ticket_id, r.customer_id, agent_ids[r.resolved_by], r.date_created, r.channel, r.category,
                 r.sub_category, r.query_text, r.sentiment, r.risk_level, r.resolution_text,
                 int(r.resolution_time_minutes), int(r.customer_satisfaction), int(r.escalated == "Yes"))
                for r in tickets.itertuples()]
        conn.executemany("INSERT INTO tickets VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
        conn.executemany("INSERT OR IGNORE INTO accounts VALUES (?)", [(a,) for a in txns.account_id.unique()])
        yn = lambda v: int(v == "Yes")  # noqa: E731
        rows = [(r.transaction_id, r.account_id, str(r.timestamp), float(r.amount_inr), r.merchant_name,
                 r.merchant_category, r.transaction_type, r.city, int(r.hour_of_day), r.day_of_week,
                 yn(r.is_international), yn(r.velocity_flag), yn(r.geo_anomaly_flag), yn(r.high_amount_flag),
                 int(r.fraud_label), None if pd.isna(r.fraud_reason) else r.fraud_reason)
                for r in txns.itertuples()]
        conn.executemany("INSERT INTO transactions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)


def query_df(sql: str, params: tuple = (), db_path=config.DB_PATH) -> pd.DataFrame:
    """Run a parameterised SELECT and return a DataFrame (never interpolate user input into sql)."""
    with connect(db_path) as conn:
        return pd.read_sql_query(sql, conn, params=params)


def fetch_tickets(category=None, risk=None, search=None, limit=25, offset=0) -> pd.DataFrame:
    """Paginated, filterable ticket listing used by the dashboard."""
    clauses, params = [], []
    if category and category != "All":
        clauses.append("t.category = ?"); params.append(category)
    if risk and risk != "All":
        clauses.append("t.risk_level = ?"); params.append(risk)
    if search:
        clauses.append("t.query_text LIKE ?"); params.append(f"%{search}%")
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    sql = (f"SELECT t.ticket_id, t.date_created, t.category, t.risk_level, t.sentiment, t.query_text, "
           f"t.resolution_text, a.agent_name, t.escalated FROM tickets t JOIN agents a USING(agent_id) "
           f"{where} ORDER BY t.date_created DESC LIMIT ? OFFSET ?")
    return query_df(sql, tuple(params) + (limit, offset))


def count_tickets(category=None, risk=None, search=None) -> int:
    clauses, params = [], []
    if category and category != "All":
        clauses.append("category = ?"); params.append(category)
    if risk and risk != "All":
        clauses.append("risk_level = ?"); params.append(risk)
    if search:
        clauses.append("query_text LIKE ?"); params.append(f"%{search}%")
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    return int(query_df(f"SELECT COUNT(*) AS n FROM tickets {where}", tuple(params)).n[0])


def log_query(result: dict, agent_decision: str = "pending") -> None:
    """Audit-log a handled query (failures are swallowed so logging never breaks the UI)."""
    try:
        with connect() as conn:
            conn.execute(
                "INSERT INTO query_log(query_text,intent,sentiment,risk_level,risk_score,suggested_actions,"
                "response_text,latency_ms,agent_decision) VALUES (?,?,?,?,?,?,?,?,?)",
                (result["query"], result["intent"], result["sentiment"]["label"], result["risk"]["level"],
                 result["risk"]["score"], "; ".join(a["action"] for a in result["actions"]),
                 result["response"], result["latency_ms"], agent_decision))
    except sqlite3.Error:
        pass


if __name__ == "__main__":
    build_database()
    print(query_df("SELECT (SELECT COUNT(*) FROM tickets) tickets, (SELECT COUNT(*) FROM transactions) txns"))
