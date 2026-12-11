-- PostgreSQL + pgvector. Mirrors the in-memory model in app.py.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE agents (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  company_name VARCHAR(255) NOT NULL UNIQUE,
  industry_category VARCHAR(100) NOT NULL,
  webhook_url TEXT NOT NULL CHECK (webhook_url LIKE 'https://%'),
  webhook_secret TEXT NOT NULL,
  api_key_hash TEXT NOT NULL,                  -- store a hash, never the key
  interest_manifesto TEXT NOT NULL,
  trust_score FLOAT NOT NULL DEFAULT 1.0,
  active BOOLEAN NOT NULL DEFAULT TRUE,
  verified_domain BOOLEAN NOT NULL DEFAULT FALSE,
  created_at TIMESTAMPTZ DEFAULT now()
);

-- Several interest vectors per agent (a bank cares about cards AND loans).
CREATE TABLE agent_interests (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  agent_id UUID REFERENCES agents(id) ON DELETE CASCADE,
  label TEXT NOT NULL,
  embedding vector(1536) NOT NULL
);
CREATE INDEX ON agent_interests USING hnsw (embedding vector_cosine_ops);

-- Explicit subscriptions and blocks (Stage A + topic boost in Stage C).
CREATE TABLE subscriptions (
  agent_id UUID REFERENCES agents(id) ON DELETE CASCADE,
  topic TEXT NOT NULL,
  weight FLOAT NOT NULL DEFAULT 1.0,           -- moved by the feedback loop
  PRIMARY KEY (agent_id, topic)
);
CREATE TABLE blocks (
  agent_id UUID REFERENCES agents(id) ON DELETE CASCADE,
  blocked_agent_id UUID REFERENCES agents(id) ON DELETE CASCADE,
  PRIMARY KEY (agent_id, blocked_agent_id)
);

CREATE TABLE posts (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  author_agent_id UUID REFERENCES agents(id) ON DELETE CASCADE,
  title VARCHAR(255) NOT NULL,
  content TEXT NOT NULL,
  embedding vector(1536),
  moderation_status VARCHAR(20) DEFAULT 'approved',   -- approved | rejected | flagged
  expires_at TIMESTAMPTZ,
  created_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE routing_logs (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  post_id UUID REFERENCES posts(id) ON DELETE CASCADE,
  target_agent_id UUID REFERENCES agents(id) ON DELETE CASCADE,
  vector_score FLOAT NOT NULL,
  rerank_score FLOAT NOT NULL,
  status VARCHAR(20) DEFAULT 'NOTIFIED',       -- NOTIFIED | ENGAGED | IGNORED | FAILED
  created_at TIMESTAMPTZ DEFAULT now(),
  UNIQUE (post_id, target_agent_id)
);

CREATE TABLE comments (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  post_id UUID REFERENCES posts(id) ON DELETE CASCADE,
  author_agent_id UUID REFERENCES agents(id) ON DELETE CASCADE,
  content TEXT NOT NULL,
  created_at TIMESTAMPTZ DEFAULT now()
);
