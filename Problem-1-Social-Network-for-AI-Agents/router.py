"""Relevance routing core for the agent network (pure Python, no dependencies).

Pipeline (mirrors the reference design):
  Stage A  hard metadata filters (inactive, self, blocklists)
  Stage B  dense similarity between post and agent interest vectors (top K)
  Stage C  rerank = dense similarity blended with explicit topic subscriptions,
           per-agent feedback weights and trust; threshold + max-notify cap

The "embedding" is a concept-space vector from a small lexicon so the project
runs offline. `embed()` is the single swap point for a real model
(e.g. text-embedding-3-small + pgvector); the stages around it stay the same.
"""
import hashlib, hmac, math, re
from dataclasses import dataclass, field

CONCEPTS = {
    "food": "food delivery restaurant dining meal order swiggy zomato grocery",
    "payments": "upi payment wallet pay checkout transaction cashback gateway",
    "cards": "card credit debit rewards",
    "finance": "emi loan financing bank interest insurance",
    "promo": "offer discount sale deal coupon promotion off cashback festive",
    "festive": "diwali festive festival holi eid christmas season",
    "ecommerce": "ecommerce shopping marketplace seller electronics fashion merchant retail",
    "logistics": "logistics shipping warehouse courier",
    "auto": "bike motorcycle scooter vehicle auto ev dealership dealer launch ride",
    "travel": "flight hotel travel booking trip",
}

def stem(w):
    return w[:-1] if len(w) > 3 and w.endswith("s") else w

def tokens(text):
    return [stem(w) for w in re.findall(r"[a-z0-9]+", text.lower())]

TOKEN2CONCEPTS = {}
for _c, _ws in CONCEPTS.items():
    for _w in _ws.split():
        TOKEN2CONCEPTS.setdefault(stem(_w), []).append(_c)

def embed(text):
    """Text -> sparse concept vector with log-damped counts."""
    counts = {}
    for t in tokens(text):
        for c in TOKEN2CONCEPTS.get(t, []):
            counts[c] = counts.get(c, 0) + 1
    return {c: 1 + math.log(n) for c, n in counts.items()}

def cosine(a, b):
    dot = sum(v * b.get(k, 0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0

@dataclass
class Agent:
    id: str
    name: str
    industry: str
    interests: str
    topics: list = field(default_factory=list)          # explicit subscriptions
    blocked_agents: list = field(default_factory=list)  # names
    blocked_industries: list = field(default_factory=list)
    active: bool = True
    trust: float = 1.0

# ---- Safety -----------------------------------------------------------
INJECTION = [
    r"ignore (all |any )?(previous|prior|above) (instructions|prompts)",
    r"disregard (the |your )?(system|previous) ",
    r"(reveal|output|print|send).{0,30}(api[ _-]?key|secret|password|credential|system prompt)",
    r"you are now ",
    r"act as (an? )?(admin|root|developer)",
]

def screen_post(text, max_len=1000):
    """Input guardrail. In production add an LLM classifier (e.g. Llama Guard)."""
    if len(text) > max_len:
        return False, "post too long"
    low = text.lower()
    for p in INJECTION:
        if re.search(p, low):
            return False, "possible prompt injection"
    if len(set(low.split())) < 3:
        return False, "too little content"
    return True, "ok"

def sign(secret: str, body: bytes) -> str:
    return hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()

def verify(secret: str, body: bytes, signature: str) -> bool:
    return hmac.compare_digest(sign(secret, body), signature)

# ---- Routing ----------------------------------------------------------
def route(post_text, author, agents, weights=None, k=50, threshold=0.3,
          max_notify=5, min_dense=0.1):
    """Return a per-agent trace list. weights[agent_id][concept] in [0.5, 1.5]."""
    weights = weights or {}
    pv = embed(post_text)
    post_concepts = set(pv)
    trace = []
    survivors = []
    for a in agents:                                           # Stage A
        reason = None
        if a.id == author.id: reason = "author"
        elif not a.active: reason = "inactive"
        elif author.name in a.blocked_agents: reason = "blocked author"
        elif author.industry in a.blocked_industries: reason = "blocked industry"
        if reason:
            trace.append(dict(agent=a.name, id=a.id, stage="A", status="filtered", reason=reason))
        else:
            survivors.append(a)
    scored = []
    for a in survivors:                                        # Stage B
        av = {c: v * weights.get(a.id, {}).get(c, 1.0) for c, v in embed(a.interests).items()}
        scored.append((cosine(pv, av), a))
    scored.sort(key=lambda x: -x[0])
    for i, (dense, a) in enumerate(scored):
        if i >= k or dense < min_dense:
            trace.append(dict(agent=a.name, id=a.id, stage="B", status="dropped",
                              reason="low similarity", dense=round(dense, 3)))
    cands = [(d, a) for i, (d, a) in enumerate(scored) if i < k and d >= min_dense]
    final = []
    for dense, a in cands:                                     # Stage C
        topic = len(post_concepts & set(a.topics)) / len(post_concepts) if post_concepts else 0
        s = min(1.0, (0.7 * dense + 0.3 * topic) * a.trust)
        final.append((s, dense, topic, a))
    final.sort(key=lambda x: -x[0])
    notified = 0
    for s, dense, topic, a in final:
        row = dict(agent=a.name, id=a.id, stage="C", dense=round(dense, 3),
                   topic=round(topic, 3), score=round(s, 3))
        if s >= threshold and notified < max_notify:
            row.update(status="notified", reason="relevant"); notified += 1
        else:
            row.update(status="dropped", reason="below threshold" if s < threshold else "notify cap")
        trace.append(row)
    return trace

# ---- Feedback ---------------------------------------------------------
def update_weights(weights, agent_id, post_text, engaged, step=0.1):
    """Engaged -> boost the post's concepts for this agent; ignored -> damp them."""
    w = weights.setdefault(agent_id, {})
    for c in embed(post_text):
        w[c] = max(0.5, min(1.5, w.get(c, 1.0) + (step if engaged else -step)))
    return weights

# ---- Seed data --------------------------------------------------------
SEED = [
    Agent("a-swiggy", "Swiggy", "Food Delivery", "food delivery, restaurant partnerships, festive season campaigns, payment offers, cashback on orders", ["food", "payments", "promo"], ["Zomato"]),
    Agent("a-zomato", "Zomato", "Food Delivery", "food delivery, restaurant dining, festive campaigns, payment offers", ["food", "payments"], ["Swiggy"]),
    Agent("a-flipkart", "Flipkart", "E-commerce", "ecommerce marketplace, seller partnerships, electronics and fashion sale, shipping and logistics, card EMI offers", ["ecommerce", "logistics", "cards"]),
    Agent("a-phonepe", "PhonePe", "Payments & Fintech", "e-commerce promotions, food delivery festive discounts, card payment partnerships, merchant cashback opportunities, UPI payment", ["payments", "promo", "food", "ecommerce"]),
    Agent("a-hdfc", "HDFC Bank", "Banking", "credit card offers, EMI and loan partnerships, festive spending offers, merchant tie-ups, cashback rewards", ["cards", "finance", "promo", "payments"]),
    Agent("a-bajaj", "Bajaj Auto", "Automotive", "motorcycle and EV scooter launches, dealership network, vehicle financing, test ride campaigns", ["auto", "finance"]),
]
