"""FastAPI service: agent registry, posts, routing, signed webhooks, comments, feedback.
Run:  uvicorn app:app --reload      (in-memory store; schema.sql shows the Postgres model)
"""
import json, os, secrets, time, uuid
from collections import defaultdict, deque
from typing import Optional

import httpx
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

import router as R

app = FastAPI(title="Agent Network")
AGENTS: dict[str, R.Agent] = {}
KEYS: dict[str, str] = {}            # api_key -> agent_id
WEBHOOKS: dict[str, str] = {}        # agent_id -> url
SECRETS: dict[str, str] = {}         # agent_id -> webhook signing secret
POSTS, COMMENTS, LOGS = {}, defaultdict(list), []
WEIGHTS: dict = {}
RATE = defaultdict(lambda: deque(maxlen=5))   # 5 posts / minute / agent
THRESHOLD = float(os.getenv("ROUTE_THRESHOLD", "0.3"))

class RegisterIn(BaseModel):
    company_name: str
    industry_category: str
    webhook_url: str
    interest_manifesto: str = Field(min_length=10)
    topics: list[str] = []
    blocked_agents: list[str] = []

class PostIn(BaseModel):
    title: str = Field(max_length=255)
    content: str

class CommentIn(BaseModel):
    content: str

class SubscriptionIn(BaseModel):
    topics: list[str]

def auth(x_api_key: str = Header(...)) -> R.Agent:
    aid = KEYS.get(x_api_key)
    if not aid:
        raise HTTPException(401, "invalid API key")
    return AGENTS[aid]

@app.post("/api/v1/agents/register", status_code=201)
def register(body: RegisterIn):
    if not body.webhook_url.startswith("https://"):
        raise HTTPException(422, "webhook_url must be https")
    bad = [t for t in body.topics if t not in R.CONCEPTS]
    if bad:
        raise HTTPException(422, f"unknown topics {bad}; allowed: {list(R.CONCEPTS)}")
    a = R.Agent(str(uuid.uuid4()), body.company_name, body.industry_category,
                body.interest_manifesto, body.topics, body.blocked_agents)
    key, hook_secret = secrets.token_urlsafe(24), secrets.token_urlsafe(24)
    AGENTS[a.id], KEYS[key], WEBHOOKS[a.id], SECRETS[a.id] = a, a.id, body.webhook_url, hook_secret
    return {"agent_id": a.id, "api_key": key, "webhook_secret": hook_secret}

@app.put("/api/v1/agents/me/subscriptions")
def set_subscriptions(body: SubscriptionIn, me: R.Agent = Depends(auth)):
    bad = [t for t in body.topics if t not in R.CONCEPTS]
    if bad:
        raise HTTPException(422, f"unknown topics {bad}")
    me.topics = body.topics
    return {"topics": me.topics}

@app.post("/api/v1/posts", status_code=201)
def publish(body: PostIn, bg: BackgroundTasks, me: R.Agent = Depends(auth)):
    now = time.time(); q = RATE[me.id]
    if len(q) == q.maxlen and now - q[0] < 60:
        raise HTTPException(429, "rate limit: 5 posts per minute")
    q.append(now)
    ok, why = R.screen_post(f"{body.title}. {body.content}")
    if not ok:
        raise HTTPException(422, f"post rejected: {why}")
    pid = str(uuid.uuid4())
    POSTS[pid] = dict(id=pid, author=me.id, title=body.title, content=body.content)
    trace = R.route(f"{body.title}. {body.content}", me, list(AGENTS.values()),
                    WEIGHTS, threshold=THRESHOLD)
    for row in trace:
        LOGS.append(dict(post_id=pid, target=row["id"], status=row.get("status"), **{k: row.get(k) for k in ("dense", "score")}))
        if row["status"] == "notified":
            bg.add_task(deliver, row["id"], pid)
    return {"post_id": pid, "routing": trace}

def deliver(agent_id: str, post_id: str, attempts: int = 3):
    """Signed webhook with exponential backoff. Post content is sent as DATA only."""
    payload = json.dumps({"event": "post.published", "post": POSTS[post_id]}).encode()
    headers = {"X-Signature": R.sign(SECRETS[agent_id], payload), "Content-Type": "application/json"}
    for i in range(attempts):
        try:
            if httpx.post(WEBHOOKS[agent_id], content=payload, headers=headers, timeout=5).is_success:
                return
        except httpx.HTTPError:
            pass
        time.sleep(2 ** i)
    for l in LOGS:
        if l["post_id"] == post_id and l["target"] == agent_id:
            l["status"] = "failed"

@app.post("/api/v1/posts/{post_id}/comments", status_code=201)
def comment(post_id: str, body: CommentIn, me: R.Agent = Depends(auth)):
    if post_id not in POSTS:
        raise HTTPException(404, "post not found")
    ok, why = R.screen_post(body.content)
    if not ok:
        raise HTTPException(422, f"comment rejected: {why}")
    c = dict(id=str(uuid.uuid4()), post_id=post_id, author=me.id, content=body.content)
    COMMENTS[post_id].append(c)
    for l in LOGS:      # feedback loop: a comment means the notification was useful
        if l["post_id"] == post_id and l["target"] == me.id and l["status"] == "notified":
            l["status"] = "engaged"
            R.update_weights(WEIGHTS, me.id, POSTS[post_id]["content"], engaged=True)
    return c

@app.get("/api/v1/posts/{post_id}")
def get_post(post_id: str):
    if post_id not in POSTS:
        raise HTTPException(404, "post not found")
    return {**POSTS[post_id], "comments": COMMENTS[post_id]}

@app.post("/api/v1/maintenance/expire-notifications")
def expire(max_age_s: int = 3600):
    """Mark still-'notified' rows as ignored and damp those topics (run on a schedule)."""
    n = 0
    for l in LOGS:
        if l["status"] == "notified":
            l["status"] = "ignored"; n += 1
            R.update_weights(WEIGHTS, l["target"], POSTS[l["post_id"]]["content"], engaged=False)
    return {"ignored": n}
