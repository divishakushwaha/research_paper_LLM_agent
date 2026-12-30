"""Run locally: python export_demo.py  (needs GROQ_API_KEY)."""
import datetime
import json
import os
import os, re

from pipe import run_smart_search_and_store

QUERIES = [
    "sign language recognition",
    "medical image segmentation",
    "retrieval augmented generation",
]

os.makedirs("demo", exist_ok=True)
index = []
for query in QUERIES:
    result = run_smart_search_and_store(query, progress=print)
    papers = result["similar_papers"]
    # Don't publish a run where the model failed partway.
    if any(p["summary"]["problem"].startswith("Summary ") or
           p["match_reason"].startswith("Relevance scoring") for p in papers):
        print(f"SKIPPED '{query}': incomplete results, run again later.")
        continue
    name = re.sub(r"\W+", "-", query.lower()) + ".json"
    with open(f"demo/{name}", "w", encoding="utf-8") as f:
        json.dump({"saved_on": str(datetime.date.today()), "result": result}, f, indent=2)
    index.append({"query": query, "file": name})

with open("demo/index.json", "w", encoding="utf-8") as f:
    json.dump(index, f, indent=2)
print(f"Saved {len(index)} of {len(QUERIES)} searches.")
