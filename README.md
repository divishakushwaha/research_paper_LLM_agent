# Research Paper Finder_LLM Agent 

An AI-powered research assistant that takes the abstract or paper title,retrieves relevant papers from arXiv, cross-references their credibility against three independent citation databases, and produces a ranked, evidence-backed list — with an optional Q&A layer for asking follow-up questions grounded in the retrieved papers.

**Live demo:** [add your deployed URL here]

Manually reviewing literature for a research project means sifting through papers that vary wildly in relevance and credibility — some are peer-reviewed and well-cited, others are unverified preprints that happen to share keywords with your search. This tool automates that first pass: it doesn't just find papers that match a topic, it scores how trustworthy each one actually is, using real citation data instead of assumptions.

Note: Due to cloud-hosting IP restrictions on academic APIs, this application is optimized for local execution as of now.

## What it does

1. **Search** — enter a topic (e.g. "sign language recognition") or a specific paper title
2. **Detection** — automatically determines whether the input is a general topic or an exact paper title, and adjusts the search strategy accordingly
3. **Relevance scoring** — an LLM scores each candidate paper's relevance to the query on a 0–10 scale, with a written justification for each score
4. **Credibility scoring** — cross-references each paper against three independent sources (Semantic Scholar, OpenAlex, Crossref) to compute a citation-based credibility score, not just raw citation count
5. **Summarization** — extracts a structured summary (problem, method, dataset, result, limitations) plus verbatim supporting quotes from each paper's abstract
6. **Q&A** — ask natural-language follow-up questions across all retrieved papers, answered using retrieval-augmented generation (RAG) grounded strictly in the stored summaries

## Architecture

```
User's browser (HTML/CSS/JS)
        │
        ▼
FastAPI backend (api.py)
        │
        ├──► arXiv API            (paper search)
        ├──► Groq API (LLM)       (relevance scoring, summarization, Q&A)
        ├──► Semantic Scholar API (citation count, venue — exact ID lookup)
        ├──► OpenAlex API         (independent citation count — cross-check)
        ├──► Crossref API         (DOI / formal publication check)
        └──► ChromaDB             (vector database — stores & retrieves summaries)
```

The frontend and backend run as a **single unified server** — FastAPI serves both the API endpoints and the static HTML/CSS/JS files from one process, so the entire app is reachable from one URL with no separate frontend server required.

---

## System Architecture & Technical Implementation

Resilient Data Ingestion & Cross-Referencing:
The pipeline queries arXiv as a primary source with an automatic fallback to OpenAlex, fetching academic papers concurrently. It computes citation velocity (citations per year) and cross-references multiple external citation databases to score paper credibility without stalling on single-source downtime.

Structured LLM Extraction & Prompt Engineering:
Raw abstracts are passed to Groq (gpt-oss-120b) via strict prompt engineering templates, forcing the model to bypass conversational filler and return strict JSON schemas containing structured fields (problem, method, dataset, results, limitations).

Chunking & Vector Database (RAG):
To optimize retrieval precision, each paper's summary is broken down via semantic chunking into granular fields rather than single massive blobs of text. These chunks are converted into embeddings and indexed in ChromaDB (a local vector database).

Retrieval-Augmented Generation (Q&A):
When a user asks a question, ChromaDB performs semantic similarity search to retrieve the exact relevant paper chunks. The LLM then acts as a grounded reasoning engine, generating answers strictly backed by the retrieved context rather than hallucinating from internal memory.

Production API & Safety Layer:
Exposed via a REST API endpoint built with FastAPI, handling CORS for frontend communication. The pipeline incorporates robust rate limiting and exponential backoff to handle HTTP 429 throttling from external academic and LLM APIs cleanly.


**Results on an 18-question evaluation set** (`openai/gpt-oss-120b`):
- Retrieval accuracy: **100%**
- Answer accuracy: **67%** (12/18)

Answer accuracy was broken down by category to identify *specific* weaknesses rather than a single opaque score:

| Category | Result |
|---|---|
| Simple fact lookup | 2/3 |
| Set completeness (listing all correct papers, not a subset) | 1/3 — weakest category |
| Negative discrimination (correctly excluding non-matches) | 3/3 |
| Cross-paper comparison | 2/2 |
| Detail precision (specific fields, not generic answers) | 0/2 — weakest category |
| Trick/robustness questions | 3/3 |
| Honest uncertainty (admitting missing data) | 1/2 |

A comparative benchmark against a reasoning model (`qwen/qwen3.6-27b`) was also run on a subset targeting the two weakest categories; it scored lower (2/5) — the reasoning step did not resolve the set-completeness or detail-precision weaknesses, and came with meaningfully higher latency and token cost. `gpt-oss-120b` was retained as the production model based on this evidence.

---

## Known limitations

* **Credibility data coverage is not universal.** Very recently published papers may not yet be indexed by Semantic Scholar or OpenAlex, even when formally published (confirmed via a real case: a recent conference paper with a registered DOI returned zero citation-source matches). A partial mitigation credits confirmed DOI status even without citation data.
* **Credibility scores are a heuristic, not a certification.** They combine citation velocity, recency, and formal-publication signals into a transparent 0–10 score with visible reasoning — they are not a claim of peer-review quality or academic authority.
* **Answer synthesis has a measured ~67% accuracy ceiling** on multi-paper questions requiring an exhaustive list, even with full retrieval context and explicit systematic-checking instructions in the prompt.
* **Free-tier hosting** means the deployed app may take 30–60 seconds to respond after a period of inactivity (cold start).

---

## Tech stack

* **Backend:** Python, FastAPI, Uvicorn
* **LLM:** Groq API (`openai/gpt-oss-120b`)
* **Vector database:** ChromaDB
* **External data sources:** arXiv API, Semantic Scholar API, OpenAlex API, Crossref API
* **Frontend:** HTML, CSS, JavaScript 
* **Deployment:** Render

## Running locally

```bash
# clone and enter the repo
git clone <your-repo-url>
cd <repo-folder>

# install dependencies
pip install -r requirements.txt

# set your Groq API key
export GROQ_API_KEY="your-key-here"

# run the server
uvicorn api:app --reload
```

Then open `http://localhost:8000` in your browser.

---

## Project background

Built as part of an AI engineering portfolio, originating from a real research bottleneck encountered while surveying literature for an Indian Sign Language recognition project — where distinguishing relevant, credible papers from loosely-related or unverifiable ones was a genuine, recurring time cost.
