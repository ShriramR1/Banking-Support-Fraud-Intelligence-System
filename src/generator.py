"""Response generation. ExtractiveGenerator is fully offline and grounded; LLMGenerator is optional."""
import os
import re

from src import config

_OPENERS = {
    "Angry": "I'm sorry for the trouble this has caused, and I understand your frustration.",
    "Frustrated": "I'm sorry this has taken longer than it should; let's get it sorted.",
    "Urgent": "Thank you for reaching out right away; we are treating this as a priority.",
    "Anxious": "I understand this is worrying, and I'm here to help.",
    "Confused": "Happy to clear this up for you.",
    "Neutral": "Thank you for contacting us.",
}
_SAFETY = "For your safety: the bank will never ask for your OTP, PIN, CVV or password, so please never share them with anyone."
_NO_GROUNDING = ("I don't have enough verified information in our policies or past cases to answer this "
                 "accurately, so I've flagged it for a human agent who will follow up with you shortly.")


def _clean_resolution(text: str) -> str:
    """Make an internal agent log customer-safe: drop internal refs and ticket-specific ids."""
    text = re.sub(r"\(Ref #\w+\)", "", text)
    text = re.sub(r"#TKT\d+", "your application", text)
    return re.sub(r"\s+", " ", text).replace(" .", ".").strip()


def _policy_gist(chunk: dict, max_lines: int = 3) -> str:
    lines = [ln.strip(" -") for ln in chunk["text"].splitlines()[1:] if ln.strip()]
    return " ".join(lines[:max_lines])


def citations(retrieved: dict, thresholds: dict) -> list:
    """Source labels for the evidence that actually passed the grounding thresholds."""
    refs = []
    for p in retrieved["policy"][:2]:
        if p["score"] >= thresholds["policy"]:
            refs.append(f"{p['source']} §{p['section']} ({p['title']})")
    if retrieved["qa"] and retrieved["qa"][0]["score"] >= thresholds["qa"]:
        refs.append(f"QA {retrieved['qa'][0]['qa_id']}: {retrieved['qa'][0]['policy_ref']}")
    if retrieved["tickets"] and retrieved["tickets"][0]["score"] >= thresholds["ticket"]:
        refs.append(f"Past case {retrieved['tickets'][0]['ticket_id']}")
    return list(dict.fromkeys(refs))


class ExtractiveGenerator:
    """Builds the reply only from retrieved text (no free-form generation => no hallucination)."""
    name = "extractive"

    def __init__(self, thresholds: dict):
        self.thresholds = thresholds

    def generate(self, query, intent, sentiment, entities, retrieved, **_) -> dict:
        qa = retrieved["qa"][0] if retrieved["qa"] else None
        ticket = retrieved["tickets"][0] if retrieved["tickets"] else None
        policy = retrieved["policy"][0] if retrieved["policy"] else None
        th = self.thresholds
        qa_ok = bool(qa and qa["score"] >= th["qa"])
        ticket_ok = bool(ticket and ticket["score"] >= th["ticket"])
        policy_ok = bool(policy and policy["score"] >= th["policy"])
        if not (qa_ok or ticket_ok or policy_ok) or intent == "General" and not (qa_ok or ticket_ok):
            return {"text": _NO_GROUNDING, "grounded": False, "sources": [], "generator": self.name}

        parts = [_OPENERS.get(sentiment["label"], _OPENERS["Neutral"])]
        if intent == "Fraud" and entities.get("amount_inr"):
            parts.append(f"I see you're reporting a transaction of ₹{entities['amount_inr']:,.0f} that you did not authorise.")
        use_qa = qa_ok and not (ticket_ok and ticket["score"] > qa["score"])  # best-matching evidence wins
        if use_qa:
            parts.append(qa["answer"])
        elif ticket_ok:
            parts.append("In similar cases we have handled this as follows: " + _clean_resolution(ticket["resolution"]))
        if policy_ok and not (use_qa or ticket_ok):  # internal policy text only as a last resort
            parts.append("As per our policy: " + _policy_gist(policy))
        if intent in ("Fraud", "Account Access"):
            parts.append(_SAFETY)
        return {"text": "\n\n".join(parts), "grounded": True, "sources": citations(retrieved, th),
                "generator": self.name}


class LLMGenerator:
    """Optional Claude-backed generator that may only use the retrieved context.

    Requires `pip install anthropic` and ANTHROPIC_API_KEY. Any failure falls back to the extractive reply.
    """
    name = "llm"

    def __init__(self, fallback: ExtractiveGenerator, model: str = config.LLM_MODEL):
        import anthropic  # imported lazily so the package stays optional
        self.client, self.model, self.fallback = anthropic.Anthropic(), model, fallback

    @staticmethod
    def available() -> bool:
        try:
            import anthropic  # noqa: F401
        except ImportError:
            return False
        return bool(os.environ.get("ANTHROPIC_API_KEY"))

    def generate(self, query, intent, sentiment, entities, retrieved, risk=None, **kw) -> dict:
        base = self.fallback.generate(query, intent, sentiment, entities, retrieved, **kw)
        if not base["grounded"]:
            return base
        context = "\n\n".join(
            [f"[POLICY] {p['text']}" for p in retrieved["policy"]] +
            [f"[PAST CASE] Q: {t['text']}\nResolution: {_clean_resolution(t['resolution'])}" for t in retrieved["tickets"]] +
            [f"[QA] Q: {q['text']}\nA: {q['answer']}" for q in retrieved["qa"]])
        system = ("You are a banking support assistant drafting a reply for a human agent to review. Answer ONLY "
                  "from the provided context; if it does not contain the answer, say you will escalate. Be concise "
                  "(under 120 words), empathetic, never ask for OTP/PIN/CVV/passwords, and never invent amounts, "
                  "dates, or policy terms.")
        user = (f"Customer message: {query}\nDetected intent: {intent}; sentiment: {sentiment['label']}; "
                f"risk: {risk['level'] if risk else 'n/a'}\n\nContext:\n{context}")
        try:
            msg = self.client.messages.create(model=self.model, max_tokens=500, system=system,
                                              messages=[{"role": "user", "content": user}])
            text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()
            if not text or re.search(r"(share|send|provide|tell).{0,20}(otp|pin|cvv|password)", text, re.I):
                return base  # empty or unsafe output -> use the grounded extractive reply
            return {**base, "text": text, "generator": f"{self.name}:{self.model}"}
        except Exception:  # network/API/auth errors
            return base
