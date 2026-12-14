import pickle
import re

import faiss
import numpy as np

from src import config
from src.data_loader import load_policy_text, load_qa_pairs, load_tickets, normalise_query
from src.embeddings import make_embedder

_SECTION_RE = re.compile(r"^(\d+)\.\s+([A-Z][A-Z &/\-—()]+)$", re.M)


def chunk_policy(doc_name: str, text: str, max_chars: int = 900) -> list:
    """Split a policy into numbered sections (further split on sub-clauses if too long)."""
    matches = list(_SECTION_RE.finditer(text))
    chunks = []
    for i, m in enumerate(matches):
        body = text[m.end(): matches[i + 1].start() if i + 1 < len(matches) else len(text)].strip()
        section, title = m.group(1), m.group(2).title()
        pieces, current = [], ""
        for line in body.splitlines():
            if current and len(current) + len(line) > max_chars and re.match(r"^\s*\d+\.\d+", line):
                pieces.append(current); current = ""
            current += line + "\n"
        pieces.append(current)
        for j, piece in enumerate(p.strip() for p in pieces if p.strip()):
            chunks.append({"type": "policy", "source": doc_name, "section": section,
                           "title": title, "part": j + 1, "text": f"{doc_name} §{section} {title}\n{piece}"})
    return chunks


class VectorStore:
    """A FAISS inner-product index over L2-normalised vectors (= cosine similarity) + metadata."""

    def __init__(self, records, vectors):
        self.records = records
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def search(self, query_vec, k, exclude=None):
        scores, ids = self.index.search(query_vec, min(len(self.records), k + 10))
        out = []
        for score, idx in zip(scores[0], ids[0]):
            rec = self.records[idx]
            if idx < 0 or (exclude and exclude(rec)):
                continue
            out.append({**rec, "score": float(score)})
        return out


class KnowledgeBase:
    """Holds three FAISS stores (policies, past tickets, QA pairs) behind one retriever."""

    def __init__(self, embedder, stores):
        self.embedder, self.stores = embedder, stores

    @classmethod
    def build(cls, backend: str = config.EMBEDDING_BACKEND):
        policy = [c for name, txt in load_policy_text().items() for c in chunk_policy(name, txt)]
        tickets = load_tickets()
        tickets = [{"type": "ticket", "ticket_id": r.ticket_id, "text": r.query_text, "intent": r.intent,
                    "risk_level": r.risk_level, "resolution": r.resolution_text, "escalated": r.escalated,
                    "template": r.template} for r in tickets.itertuples()]
        qa = [{"type": "qa", "qa_id": r.id, "text": r.question, "answer": r.answer, "intent": r.intent,
               "policy_ref": r.policy_ref, "risk_level": r.risk_level, "suggested_action": r.suggested_action}
              for r in load_qa_pairs().itertuples()]
        embedder = make_embedder([r["text"] for r in policy + tickets + qa], backend)
        stores = {name: VectorStore(recs, embedder.encode([r["text"] for r in recs]))
                  for name, recs in [("policy", policy), ("ticket", tickets), ("qa", qa)]}
        return cls(embedder, stores)

    def retrieve(self, query: str, intent: str = "General", exclude_qa_id=None) -> dict:
        """Return top-k policy chunks, similar past tickets (de-duplicated by template) and QA pairs."""
        qvec = self.embedder.encode([query])
        preferred = config.INTENT_POLICY_PREFERENCE.get(intent, [])
        policies = self.stores["policy"].search(qvec, 15)
        for p in policies:  # soft boost for documents matching the predicted intent
            p["boosted_score"] = p["score"] + (config.INTENT_BOOST if p["source"] in preferred else 0.0)
        policies = sorted(policies, key=lambda p: -p["boosted_score"])[: config.TOP_K_POLICY]

        boost = lambda r: r["score"] + (config.INTENT_BOOST if r.get("intent") == intent else 0.0)  # noqa: E731
        seen, tickets = set(), []
        for t in sorted(self.stores["ticket"].search(qvec, 40), key=lambda r: -boost(r)):
            if t["template"] not in seen:
                seen.add(t["template"]); tickets.append(t)
        qa = self.stores["qa"].search(qvec, 10,
                                      exclude=(lambda r: r["qa_id"] == exclude_qa_id) if exclude_qa_id else None)
        qa = sorted(qa, key=lambda r: -boost(r))
        return {"policy": policies, "tickets": tickets[: config.TOP_K_TICKETS], "qa": qa[: config.TOP_K_QA]}

    def save(self, path):
        with open(path, "wb") as fh:
            pickle.dump({"embedder": self.embedder,
                         "stores": {k: (v.records, faiss.serialize_index(v.index)) for k, v in self.stores.items()}}, fh)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as fh:
            blob = pickle.load(fh)
        stores = {}
        for name, (records, raw) in blob["stores"].items():
            store = VectorStore.__new__(VectorStore)
            store.records, store.index = records, faiss.deserialize_index(raw)
            stores[name] = store
        return cls(blob["embedder"], stores)
