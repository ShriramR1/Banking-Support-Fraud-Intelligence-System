import json

import pandas as pd
import streamlit as st

from src import config, database
from src.pipeline import SupportPipeline, sample_transactions

st.set_page_config(page_title="Banking Support & Fraud Intelligence", page_icon="🏦", layout="wide")
RISK_STYLE = {"High": ("🔴", "#c62828"), "Medium": ("🟠", "#ef6c00"), "Low": ("🟢", "#2e7d32")}
SAMPLES = ["I see a transaction of ₹10,000 I didn't make",
           "A stranger asked for my OTP and now ₹64,000 is missing, URGENT!!",
           "My video KYC keeps failing and my account is restricted",
           "Why was my home loan application rejected?",
           "I can't log in to net banking, it says my account is locked",
           "What are your branch timings?"]


@st.cache_resource(show_spinner="Loading models and knowledge base…")
def get_pipeline(use_llm: bool) -> SupportPipeline:
    return SupportPipeline.load(use_llm=use_llm)


@st.cache_data(ttl=300)
def cached_sql(sql: str) -> pd.DataFrame:
    return database.query_df(sql)


def risk_badge(level: str, score: int) -> None:
    icon, colour = RISK_STYLE[level]
    st.markdown(f"<div style='padding:12px;border-radius:8px;background:{colour};color:white;text-align:center;"
                f"font-size:22px'>{icon} {level.upper()} RISK &nbsp;({score}/100)</div>", unsafe_allow_html=True)


try:
    use_llm = st.sidebar.toggle("Use Claude LLM for wording (needs ANTHROPIC_API_KEY)", value=False)
    pipeline = get_pipeline(use_llm)
except FileNotFoundError as err:
    st.error(f"{err}")
    st.stop()

st.sidebar.markdown(f"**Embeddings:** `{pipeline.kb.embedder.name}`  \n**Generator:** `{pipeline.generator.name}`")
st.sidebar.caption("Synthetic data only. Suggestions are for human-agent review.")
st.title("🏦 Banking Support & Fraud Intelligence")
tab_assist, tab_fraud, tab_tickets, tab_analytics, tab_metrics, tab_log = st.tabs(
    ["💬 Support Assistant", "🕵️ Fraud Analyzer", "🎫 Ticket Explorer", "📊 Analytics", "🧪 Model Metrics", "📝 Query Log"])

# ---------------------------------------------------------------- Support Assistant
with tab_assist:
    st.caption("Try a sample or type a customer message:")
    cols = st.columns(3)
    for i, sample in enumerate(SAMPLES):
        if cols[i % 3].button(sample, key=f"s{i}", width="stretch"):
            st.session_state["query"] = sample
    query = st.text_area("Customer query", key="query", height=80, placeholder="I see a transaction of ₹10,000 I didn't make")
    attach_txn = st.checkbox("Attach a transaction to score (optional)")
    txn = None
    if attach_txn:
        sample_df = sample_transactions(30)
        pick = st.selectbox("Recent transaction", sample_df.transaction_id,
                            format_func=lambda t: f"{t} — ₹{sample_df.set_index('transaction_id').loc[t, 'amount_inr']:,.0f} "
                                                  f"({sample_df.set_index('transaction_id').loc[t, 'city']})")
        txn = sample_df.set_index("transaction_id").loc[pick].to_dict()
    if st.button("Analyse", type="primary") and query.strip():
        try:
            st.session_state["result"] = pipeline.handle(query, transaction=txn)
        except Exception as exc:  # surface a friendly error instead of a stack trace
            st.error(f"Could not process the query: {exc}")
    res = st.session_state.get("result")
    if res:
        left, right = st.columns([2, 1])
        with right:
            risk_badge(res["risk"]["level"], res["risk"]["score"])
            st.metric("Intent", f"{res['intent']}", f"{res['intent_confidence']:.0%} confidence", delta_color="off")
            st.metric("Sentiment", res["sentiment"]["label"], f"urgency {res['sentiment']['urgency']:.2f}", delta_color="off")
            st.caption(f"Latency {res['latency_ms']} ms · generator `{res['generator']}`")
            with st.expander("Why this risk level?", expanded=True):
                for reason in res["risk"]["reasons"] or ["No elevated risk signals"]:
                    st.write("•", reason)
        with left:
            st.subheader("Suggested response (agent review)")
            edited = st.text_area("Edit before sending", res["response"], height=260, label_visibility="collapsed")
            if not res["grounded"]:
                st.warning("Low retrieval confidence: no grounded answer, routed to a human agent.")
            if res["sources"]:
                st.caption("Sources: " + " · ".join(res["sources"]))
            st.subheader("Recommended actions")
            for a in res["actions"]:
                badge = {"Urgent": "🚨", "High": "⚠️", "Normal": "▫️"}[a["priority"]]
                st.write(f"{badge} **{a['action']}** — _{a['reason']}_")
            c1, c2 = st.columns(2)
            if c1.button("✅ Approve & log"):
                database.log_query({**res, "response": edited}, "approved"); st.success("Logged as approved")
            if c2.button("⬆️ Escalate & log"):
                database.log_query({**res, "response": edited}, "escalated"); st.success("Logged as escalated")
        with st.expander("Retrieved evidence"):
            st.markdown("**Policies**")
            for p in res["retrieved"]["policy"]:
                st.text(f"[{p['score']:.2f}] {p['text'][:400]}")
            st.markdown("**Similar past tickets**")
            for t in res["retrieved"]["tickets"]:
                st.text(f"[{t['score']:.2f}] {t['ticket_id']} ({t['risk_level']}): {t['text']}\n   → {t['resolution'][:200]}")
            st.markdown("**Similar QA cases**")
            for q in res["retrieved"]["qa"]:
                st.text(f"[{q['score']:.2f}] {q['qa_id']}: {q['text']}")
            if res["amount_pattern"]:
                st.markdown("**Transaction pattern for this amount**"); st.json(res["amount_pattern"])
            if res["transaction_score"]:
                st.markdown("**Attached transaction score**"); st.json(res["transaction_score"])

# ---------------------------------------------------------------- Fraud Analyzer
with tab_fraud:
    st.subheader("Score a transaction")
    c = st.columns(3)
    amount = c[0].number_input("Amount (₹)", 1.0, 1_000_000.0, 10_000.0, step=500.0)
    hour = c[1].slider("Hour of day", 0, 23, 2)
    ttype = c[2].selectbox("Type", ["UPI", "Debit Card", "Credit Card", "Net Banking", "ATM", "Card-Not-Present", "NEFT"])
    c = st.columns(3)
    city = c[0].selectbox("City", ["Mumbai", "Delhi", "Bangalore", "Pune", "Chennai", "Dubai", "London", "Singapore", "Unknown"])
    merchant = c[1].selectbox("Merchant category", ["Grocery", "E-commerce", "Food Delivery", "Travel", "Crypto", "Unknown", "International"])
    day = c[2].selectbox("Day", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
    if st.button("Score transaction"):
        out = pipeline.fraud_model.score({"amount_inr": amount, "hour_of_day": hour, "transaction_type": ttype,
                                          "city": city, "merchant_category": merchant, "day_of_week": day})
        st.progress(out["combined_risk"], text=f"Combined fraud risk {out['combined_risk']:.0%} "
                                               f"(ML {out['ml_probability']:.0%} + {len(out['rule_flags'])} rule flags)")
        for flag in out["rule_flags"]:
            st.write("⚠️", flag)
        st.json(pipeline.fraud_model.amount_pattern(amount))
    st.subheader("What drives the ML model")
    st.bar_chart(
    pipeline.fraud_model.feature_importance(8).set_index("feature"),
    color="#F4D49A"
)
# ---------------------------------------------------------------- Ticket Explorer (SQL, paginated)
with tab_tickets:
    f = st.columns(4)
    cat = f[0].selectbox("Category", ["All", "Fraud/Unauthorized", "Loan", "KYC", "Account Access"])
    rsk = f[1].selectbox("Risk", ["All", "High", "Medium", "Low"])
    text = f[2].text_input("Search text")
    size = f[3].selectbox("Page size", [10, 25, 50], index=1)
    total = database.count_tickets(cat, rsk, text)
    pages = max(1, -(-total // size))
    page = st.number_input("Page", 1, pages, 1)
    st.caption(f"{total} tickets · page {page}/{pages}")
    st.dataframe(database.fetch_tickets(cat, rsk, text, size, (page - 1) * size), width="stretch", hide_index=True)

# ---------------------------------------------------------------- Analytics
with tab_analytics:
    a, b = st.columns(2)
    a.subheader("Tickets by category & risk")
    a.bar_chart(
    cached_sql("SELECT category, risk_level, COUNT(*) n FROM tickets GROUP BY 1,2")
    .pivot(index="category", columns="risk_level", values="n").fillna(0),
    color=["#A8D5A2", "#FFE69A", "#F2A6A6"]
)
    b.subheader("Avg resolution time (min)")
    b.bar_chart(
    cached_sql("SELECT category, AVG(resolution_time_minutes) minutes FROM tickets GROUP BY 1").set_index("category"),
    color="#A9CBEF"
)
    a.bar_chart(
    cached_sql("SELECT fraud_reason, COUNT(*) n FROM transactions WHERE fraud_label=1 GROUP BY 1").set_index("fraud_reason"),
    color="#D9C7F2"
)
    b.subheader("Fraud rate by transaction type")
    b.bar_chart(
    cached_sql("SELECT transaction_type, AVG(fraud_label) fraud_rate FROM transactions GROUP BY 1").set_index("transaction_type"),
    color="#A8D8D0"
)
    st.subheader("Customer satisfaction by category")
    st.dataframe(cached_sql("SELECT category, ROUND(AVG(customer_satisfaction),2) avg_csat, "
                            "SUM(escalated) escalated FROM tickets GROUP BY 1"), hide_index=True)

# ---------------------------------------------------------------- Metrics
with tab_metrics:
    path = config.ARTIFACT_DIR / "metrics.json"
    if path.exists():
        m = json.loads(path.read_text(encoding="utf-8"))
        st.info(m["fraud_data_caveat"])
        c = st.columns(4)
        c[0].metric("Intent acc. (held-out QA)", f"{m['intent']['qa_holdout_accuracy']:.0%}")
        c[1].metric("Intent acc. (grouped CV)", f"{m['intent']['ticket_group_cv_accuracy']:.0%}")
        c[2].metric("Policy hit@3", f"{m['retrieval']['policy_hit_at_3']:.0%}")
        c[3].metric("Fraud F1 (behavioural)", f"{m['fraud_model_5fold_cv']['behavioural']['f1']:.2f}")
        st.json(m)
    else:
        st.warning("Run `python evaluate.py` to generate metrics.")

# ---------------------------------------------------------------- Log
with tab_log:
    st.dataframe(database.query_df("SELECT * FROM query_log ORDER BY log_id DESC LIMIT 100"), width="stretch", hide_index=True)
