# Research Paper Finder — LLM Agent

An AI-powered research assistant that takes a topic or paper title, retrieves relevant papers from arXiv, cross-references their credibility against three independent citation databases, and produces a ranked, evidence-backed list — with an optional Q&A layer for asking follow-up questions grounded in the retrieved paper summaries.

**Live demo:** https://research-agent-8hw7.onrender.com/

Manually reviewing literature for a research project means sifting through papers that vary wildly in relevance and credibility — some are peer-reviewed and well-cited, others are unverified preprints that happen to share keywords with your search. This tool automates that first pass: it doesn't just find papers that match a topic, it scores how trustworthy each one actually is using real citation data instead of assumptions.

> **Note:** To avoid cloud-hosting IP restrictions and free-tier rate limits on academic APIs, the deployed app runs in a **Demo + Live Search hybrid mode**. Saved demo searches load instantly from precomputed JSON snapshots, while live queries hit the FastAPI backend on demand (with concurrent lookups and per-paper caching).

## What It Does
1. **Search** — Enter a topic (e.g., `"sign language recognition"`) or a specific paper title.
2. **Detection** — Automatically determines whether the input is a general topic or an exact paper title, and adjusts the search strategy accordingly.
3. **Relevance scoring** — An LLM scores each candidate paper's relevance to the query on a 0–10 scale, with a written justification for each score.
4. **Credibility scoring** — Cross-references each paper against three independent sources (Semantic Scholar, OpenAlex, Crossref) to compute a citation-based credibility score, not just raw citation count.
5. **Summarization** — Extracts a structured summary (`problem`, `method`, `dataset`, `result`, `limitations`) plus verbatim supporting quotes from each paper's abstract.
6. **Q&A** — Ask natural-language follow-up questions across all retrieved papers, answered using context grounded strictly in the stored structured summaries.

## Architecture
```text
User's browser (Static HTML/CSS/JS — loads Demo mode instantly)
        │
        ├──► Precomputed demo/ JSON snapshots (zero-latency saved searches)
        │
        ▼
FastAPI backend (api.py on Render)
        │
        ├──► arXiv API            (paper search)
        ├──► Groq API (LLM)       (relevance scoring, summarization, Q&A)
        ├──► Semantic Scholar API (citation count, venue — exact ID lookup)
        ├──► OpenAlex API         (independent citation count & fallback)
        ├──► Crossref API         (DOI / formal publication check)
        └──► ChromaDB             (local storage for structured summaries)
