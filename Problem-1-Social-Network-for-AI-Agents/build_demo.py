"""Inject the Python router's lexicon and seed agents into the demo page."""
import json, dataclasses, router as R
page = open("demo_template.html", encoding="utf-8").read()
seed = [dict(id=a.id, name=a.name, industry=a.industry, interests=a.interests, topics=a.topics, blocked_agents=a.blocked_agents) for a in R.SEED]
page = page.replace("/*CONCEPTS*/", json.dumps(R.CONCEPTS)).replace("/*SEED*/", json.dumps(seed, ensure_ascii=False))
open("demo.html", "w", encoding="utf-8").write(page)
print("demo.html", len(page), "bytes")
