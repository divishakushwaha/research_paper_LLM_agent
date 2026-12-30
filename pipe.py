import os
os.environ["ANONYMIZED_TELEMETRY"] = "False"
import sys
import json
import re
import time
import datetime
import concurrent.futures
import requests
import arxiv
import chromadb
from chromadb import Documents, EmbeddingFunction, Embeddings
from chromadb.config import Settings
from groq import Groq

LLM_MODEL = "openai/gpt-oss-120b"
COLLECTION_NAME = "paper_summaries"
MAX_RESULTS = 7
TOP_N_PAPERS = 5
SEMANTIC_SCHOLAR_API = "https://api.semanticscholar.org/graph/v1/paper/search"
OPENALEX_API = "https://api.openalex.org/works"
CROSSREF_API = "https://api.crossref.org/works"

# ---- Timeouts (seconds).
ARXIV_TIMEOUT = 40
ARXIV_EXACT_TIMEOUT = 20
GROQ_SDK_TIMEOUT = 25
GROQ_HARD_TIMEOUT = 35
CRED_TIMEOUT = 25
WORKERS = 2


class StageTimeout(Exception):
    pass


def call_with_timeout(fn, seconds, label, *args, **kwargs):
    """Run fn(*args, **kwargs) and stop WAITING after `seconds`.

    Important detail: the executor is shut down with wait=False. Using
    `with ThreadPoolExecutor(...)` here would silently wait for the hung
    thread on exit and defeat the whole point of the timeout.
    """
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = executor.submit(fn, *args, **kwargs)
    try:
        return future.result(timeout=seconds)
    except concurrent.futures.TimeoutError:
        raise StageTimeout(f"{label} did not respond within {seconds}s")
    finally:
        executor.shutdown(wait=False)


def _noop(message: str):
    pass


def _s2_headers():
    key = os.environ.get("SEMANTIC_SCHOLAR_API_KEY")
    return {"x-api-key": key} if key else None


def _with_key(url: str, params: dict) -> dict:
    key = os.environ.get("OPENALEX_API_KEY")
    return {**params, "api_key": key} if key and url.startswith(OPENALEX_API) else params


def safe_get(url: str, params: dict, max_retries: int = 1, headers=None):
    for attempt in range(max_retries + 1):
        try:
            response = requests.get(url, params=_with_key(url, params), headers=headers, timeout=8)
            if response.status_code == 429:
                if attempt < max_retries:
                    time.sleep(4)
                    continue
                return None
            return response
        except requests.RequestException:
            return None
    return None


RELEVANCE_GATE_PROMPT = """You are evaluating how well a paper matches a research topic, to help rank and select the best papers from a batch.

Topic being researched: {topic}

Paper title: {title}
Paper abstract: {abstract}

Score how well this paper matches the topic and explain the match to the original title/topic.
Respond with ONLY valid JSON in this exact form, no markdown fences, no preamble:
{{"relevance_score": <integer 0-10>, "match_reason": "1-2 sentences on specifically what in this paper matches (or doesn't match) the topic '{topic}'"}}
"""

SUMMARY_SCHEMA_PROMPT = """You are a research assistant extracting structured information from a paper abstract.

Given the title and abstract below, extract the following fields as JSON:
- "problem": what problem the paper addresses (1 sentence)
- "method": the core technique/approach used (1-2 sentences)
- "dataset": dataset(s) used, if mentioned, else "not specified"
- "result": key reported result or finding (1 sentence)
- "limitations": any limitations mentioned or reasonably inferred (1 sentence)
- "supporting_quotes": a list of 2-3 short EXACT sentences copied verbatim from the abstract below that best support the problem/method/result above. Do not paraphrase these - copy them exactly as written in the abstract.

Respond with ONLY valid JSON, no markdown fences, no preamble.

Title: {title}

Abstract: {abstract}
"""

ANSWER_PROMPT = """You are answering a research question using the paper summaries provided below as your only source of truth. Cite paper titles when you use information from them.

STRICT RULE: only state facts, languages, methods, or details that are explicitly written in the paper summaries below. If the summaries don't contain enough information to fully answer, say so honestly and do NOT guess, infer, or invent specifics (e.g. don't name languages, datasets, or methods that aren't in the text below, even as examples).

Some chunks below are labeled "Credibility" - these give real citation counts, venue, and a 0-10 credibility score for each paper (0 means not found in the citation database, not "bad"). Use these ONLY when the question is actually about credibility, reliability, citation counts, or which paper to trust more - do not bring them up for unrelated questions.

IMPORTANT - work through this systematically, don't skim: before writing your final answer, go through the summaries paper by paper (there may be multiple chunks per paper - treat all chunks with the same title as ONE paper) and check each one individually against the question. Do this checking step silently, then write ONLY your final answer - do not show your paper-by-paper checking in the output, just make sure every relevant paper from that check ends up mentioned in the final answer.

Keep your answer as concise as the question allows - a couple of sentences if a simple answer suffices, longer (with a table if helpful) only if the question genuinely requires comparing multiple papers in detail.

Question: {question}

Paper summaries:
{context}

Answer:
"""


def clean_json_response(raw: str) -> str:
    raw = raw.strip()
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    raw = raw.replace("```json", "").replace("```", "").strip()
    return raw


# ---------------------------------------------------------------- Groq

def get_client() -> Groq:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set on this server. Add it in the host's environment settings."
        )
    return Groq(api_key=api_key, timeout=GROQ_SDK_TIMEOUT, max_retries=0)


def _groq_once(client: Groq, prompt: str, temperature: float) -> str:
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
    )
    return response.choices[0].message.content


def safe_groq_call(client: Groq, prompt: str, temperature: float,
                   max_retries: int = 2, label: str = "Groq API") -> str:
    for attempt in range(max_retries + 1):
        try:
            return call_with_timeout(
                _groq_once, GROQ_HARD_TIMEOUT, label, client, prompt, temperature
            )
        except StageTimeout:
            raise StageTimeout(
                f"{label}: the Groq API did not respond within {GROQ_HARD_TIMEOUT}s "
                f"(it may be unreachable from this server)"
            )
        except Exception as e:
            if type(e).__name__ == "APITimeoutError":
                raise StageTimeout(
                    f"{label}: the Groq API timed out after {GROQ_SDK_TIMEOUT}s"
                )
            is_rate_limit = "429" in str(e) or "rate_limit" in str(e).lower()
            if is_rate_limit and attempt < max_retries:
                wait = 8 * (attempt + 1)
                print(f"    Rate limited, waiting {wait}s before retry...")
                time.sleep(wait)
                continue
            raise


# --------------------------------------------------------------- arXiv

def _arxiv_fetch(query: str, max_results: int):
    client = arxiv.Client(page_size=max_results, delay_seconds=3, num_retries=2)
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )
    return list(client.results(search))


def _to_paper_dicts(results):
    return [{
        "id": r.entry_id.split("/")[-1],
        "title": r.title.strip().replace("\n", " "),
        "abstract": r.summary.strip().replace("\n", " "),
        "url": r.entry_id,
        "published": str(r.published.date()),
    } for r in results]


def _openalex_arxiv_fallback_fetch(query: str, max_results: int):
    """Fallback search using OpenAlex when export.arxiv.org times out or fails on cloud hosts like Render."""
    url = OPENALEX_API
    params = {
        "search": query,
        "per_page": max_results,
    }
    response = safe_get(url, params=params)
    if response is None or response.status_code != 200:
        return []

    data = response.json().get("results", [])
    paper_dicts = []
    for work in data:
        work_id = work.get("id", "").split("/")[-1]

        ids = work.get("ids", {})
        arxiv_id = ids.get("arxiv")

        if not arxiv_id:
            primary = work.get("primary_location") or {}
            landing = primary.get("landing_page_url", "")
            if "arxiv.org" in landing:
                arxiv_id = landing.split("/")[-1].replace("v1", "").replace("v2", "")

        paper_id = arxiv_id if arxiv_id else work_id

        # Reconstruct abstract from OpenAlex inverted index
        abstract_inverted = work.get("abstract_inverted_index")
        abstract = "Abstract not available."
        if abstract_inverted:
            try:
                word_index = []
                for k, v in abstract_inverted.items():
                    for pos in v:
                        word_index.append([k, pos])
                word_index.sort(key=lambda x: x[1])
                abstract = " ".join(pair[0] for pair in word_index)
            except Exception:
                pass

        title = work.get("display_name") or work.get("title") or "Untitled"
        published = work.get("publication_date") or str(work.get("publication_year", ""))
        url_val = f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else work.get("doi") or work.get("id")

        paper_dicts.append({
            "id": paper_id,
            "title": title.strip().replace("\n", " "),
            "abstract": abstract.strip().replace("\n", " "),
            "url": url_val,
            "published": published,
        })
    return paper_dicts


def search_arxiv(topic: str, max_results: int = MAX_RESULTS):
    """Primary search via arXiv with automatic fallback to OpenAlex if arXiv times out or blocks the connection."""
    try:
        results = call_with_timeout(
            _arxiv_fetch, ARXIV_TIMEOUT, "arXiv search", topic, max_results
        )
        return _to_paper_dicts(results)
    except Exception as e:
        print(f"arXiv direct search failed/timed out ({e}). Falling back to OpenAlex API...")
        fallback_results = _openalex_arxiv_fallback_fetch(topic, max_results)
        if not fallback_results:
            raise RuntimeError(f"Both arXiv and OpenAlex fallback failed for query: {topic}")
        return fallback_results


def search_arxiv_exact_title(title_query: str, max_results: int = 3):
    """Exact-title lookup via arXiv's ti:"..." syntax. Any failure or
    timeout just returns [] so the caller falls back to a topic search."""
    try:
        results = call_with_timeout(
            _arxiv_fetch, ARXIV_EXACT_TIMEOUT, "arXiv exact-title check",
            f'ti:"{title_query}"', max_results,
        )
        return _to_paper_dicts(results)
    except Exception as e:
        print(f"Exact-title check skipped ({e})")
        return []


# --------------------------------------------------------- credibility

def _query_semantic_scholar(arxiv_id: str, title: str):
    response = safe_get(
        f"https://api.semanticscholar.org/graph/v1/paper/arXiv:{arxiv_id}",
        params={"fields": "title,citationCount,venue,year"},
        headers=_s2_headers(),
    )
    if response is not None and response.status_code == 200:
        match = response.json()
        return {
            "citation_count": match.get("citationCount"),
            "venue": match.get("venue") or "not specified",
            "year": match.get("year"),
            "match_method": "arxiv_id",
        }

    response = safe_get(
        SEMANTIC_SCHOLAR_API,
        params={"query": title, "fields": "title,citationCount,venue,year", "limit": 1},
        headers=_s2_headers(),
    )
    if response is None:
        return None
    try:
        response.raise_for_status()
        data = response.json().get("data", [])
        if not data:
            return None
        match = data[0]
        return {
            "citation_count": match.get("citationCount"),
            "venue": match.get("venue") or "not specified",
            "year": match.get("year"),
            "match_method": "title_search",
        }
    except (requests.RequestException, KeyError, IndexError, ValueError):
        return None


def _query_openalex(arxiv_id: str, title: str):
    response = safe_get(OPENALEX_API, params={"search": title, "per_page": 3})
    if response is None:
        return None
    try:
        response.raise_for_status()
        results = response.json().get("results", [])
        if not results:
            return None

        our_words = set(title.lower().split())
        best_match, best_overlap = None, 0.0
        for candidate in results:
            cand_words = set((candidate.get("title") or "").lower().split())
            if not our_words:
                continue
            overlap = len(our_words & cand_words) / len(our_words)
            if overlap > best_overlap:
                best_match, best_overlap = candidate, overlap

        if best_match is None or best_overlap < 0.6:
            return None

        primary = best_match.get("primary_location") or {}
        return {
            "citation_count": best_match.get("cited_by_count"),
            "venue": (primary.get("source") or {}).get("display_name"),
            "year": best_match.get("publication_year"),
            "match_method": f"title_search ({best_overlap:.0%} word overlap)",
        }
    except (requests.RequestException, KeyError, IndexError, AttributeError, ValueError):
        return None


def _query_crossref(title: str):
    response = safe_get(CROSSREF_API, params={"query.bibliographic": title, "rows": 1})
    if response is None:
        return None
    try:
        response.raise_for_status()
        items = response.json().get("message", {}).get("items", [])
        if not items:
            return None
        match = items[0]
        return {
            "has_doi": bool(match.get("DOI")),
            "publisher": match.get("publisher"),
            "container_title": (match.get("container-title") or [None])[0],
        }
    except (requests.RequestException, KeyError, IndexError, ValueError):
        return None


def get_credibility_info(paper: dict) -> dict:
    title = paper["title"]
    arxiv_id = re.sub(r"v\d+$", "", paper["id"])

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=3)
    futures = {
        "s2": pool.submit(_query_semantic_scholar, arxiv_id, title),
        "oa": pool.submit(_query_openalex, arxiv_id, title),
        "cr": pool.submit(_query_crossref, title),
    }
    deadline = time.time() + CRED_TIMEOUT
    found = {}
    for key, future in futures.items():
        try:
            found[key] = future.result(timeout=max(0.1, deadline - time.time()))
        except Exception:
            found[key] = None
    pool.shutdown(wait=False)

    s2, oa, cr = found["s2"], found["oa"], found["cr"]
    sources_found = sum(x is not None for x in [s2, oa, cr])

    if s2 is not None and s2.get("citation_count") is not None:
        citation_count = s2["citation_count"]
    elif oa is not None and oa.get("citation_count") is not None:
        citation_count = oa["citation_count"]
    else:
        citation_count = None

    citation_disagreement = None
    s2_count = (s2 or {}).get("citation_count")
    oa_count = (oa or {}).get("citation_count")
    if s2_count is not None and oa_count is not None and max(s2_count, oa_count) > 0:
        ratio = max(s2_count, oa_count) / max(min(s2_count, oa_count), 1)
        citation_disagreement = ratio > 2.0

    return {
        "citation_count": citation_count,
        "citation_counts_by_source": {
            "semantic_scholar": s2_count,
            "openalex": oa_count,
        },
        "match_methods": {
            "semantic_scholar": (s2 or {}).get("match_method"),
            "openalex": (oa or {}).get("match_method"),
        },
        "citation_disagreement": citation_disagreement,
        "year": (s2 or {}).get("year") or (oa or {}).get("year"),
        "venue": (s2 or {}).get("venue") or (oa or {}).get("venue") or "not specified",
        "has_doi": (cr or {}).get("has_doi", False),
        "sources_found": sources_found,
    }


def score_credibility(info: dict) -> dict:
    current_year = datetime.datetime.now().year
    reasons = []

    if info["citation_count"] is None or info["sources_found"] == 0:
        if info["has_doi"]:
            return {
                "score": 3,
                "reasons": [
                    "Not yet indexed by citation-count sources (likely very recent), but confirmed formally published via a registered DOI (Crossref) - some credibility signal despite no citation data yet."],
            }
        return {
            "score": 0,
            "reasons": [
                "Not found in any citation database (Semantic Scholar, OpenAlex, or Crossref) - may be very new, very niche, or the lookup timed out."],
        }

    count = info["citation_count"]
    year = info["year"]

    if year:
        age = max(current_year - year, 1)
        velocity = count / age
    else:
        velocity = count
        age = None

    if velocity >= 20:
        base = 10
    elif velocity >= 10:
        base = 8
    elif velocity >= 4:
        base = 6
    elif velocity >= 1:
        base = 4
    elif velocity > 0:
        base = 2
    else:
        base = 1
    reasons.append(
        f"Citation velocity: {velocity:.1f}/year ({count} citations over {age or '?'} years) -> base score {base}")

    if year and (current_year - year) <= 2:
        base = min(base + 2, 10)
        reasons.append(
            "Recency bonus (+2, capped at 10): published within the last 2 years, citations haven't caught up yet")

    if info["has_doi"]:
        base = min(base + 1, 10)
        reasons.append(
            "Formal publication bonus (+1): has a registered DOI (Crossref), indicating formal journal/conference publication rather than preprint-only")

    if info["citation_disagreement"] is True:
        reasons.append(
            f"CAUTION: citation counts disagree across sources ({info['citation_counts_by_source']}) - treat this score as less certain.")
    elif info["sources_found"] >= 2:
        reasons.append(f"Confirmed by {info['sources_found']}/3 sources - citation count is cross-verified.")

    return {"score": base, "reasons": reasons}


# ------------------------------------------------- LLM scoring/summary

def score_relevance(client: Groq, topic: str, paper: dict) -> dict:
    prompt = RELEVANCE_GATE_PROMPT.format(
        topic=topic, title=paper["title"], abstract=paper["abstract"]
    )
    content = safe_groq_call(client, prompt, temperature=0.0, label="Relevance scoring")
    raw = clean_json_response(content)
    try:
        verdict = json.loads(raw)
        verdict["relevance_score"] = int(verdict.get("relevance_score", 5))
        verdict.setdefault("match_reason", "no reason returned")
        return verdict
    except (json.JSONDecodeError, ValueError, TypeError):
        return {"relevance_score": 5, "match_reason": "relevance scoring failed to parse"}


EMPTY_SUMMARY = {
    "problem": "Summary unavailable (the language model did not respond in time).",
    "method": "not available",
    "dataset": "not available",
    "result": "not available",
    "limitations": "not available",
    "supporting_quotes": [],
}


def summarize_paper(client: Groq, paper: dict) -> dict:
    prompt = SUMMARY_SCHEMA_PROMPT.format(
        title=paper["title"], abstract=paper["abstract"]
    )
    content = safe_groq_call(client, prompt, temperature=0.2, label="Summarization")
    raw = clean_json_response(content)
    try:
        structured = json.loads(raw)
        for key, default in EMPTY_SUMMARY.items():
            structured.setdefault(key, [] if key == "supporting_quotes" else "not available")
        return structured
    except json.JSONDecodeError:
        return {**EMPTY_SUMMARY, "problem": "Summary could not be parsed."}


# ----------------------------------------------------------- ChromaDB

class DummyEmbeddingFunction(EmbeddingFunction):
    def __init__(self):
        pass

    def __call__(self, input: Documents) -> Embeddings:
        return [[0.0] * 10 for _ in input]

    @staticmethod
    def name() -> str:
        return "dummy_ef"

    def get_config(self):
        return {}

    @staticmethod
    def build_from_config(config):
        return DummyEmbeddingFunction()


def get_collection():
    db_client = chromadb.EphemeralClient(
        settings=Settings(anonymized_telemetry=False)
    )
    return db_client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=DummyEmbeddingFunction(),
    )


def store_summaries(papers_with_summaries: list):
    collection = get_collection()

    ids, documents, metadatas = [], [], []
    for paper in papers_with_summaries:
        s = paper["summary"]
        base_meta = {
            "title": paper["title"],
            "url": paper["url"],
            "published": paper["published"],
            "relevance_score": paper.get("relevance_score") or 0,
            "citation_count": paper.get("citation_count") if paper.get("citation_count") is not None else -1,
            "credibility_score": paper.get("credibility_score") or 0,
            "venue": paper.get("venue") or "not specified",
        }
        for field in ["problem", "method", "dataset", "result", "limitations"]:
            ids.append(f"{paper['id']}_{field}")
            documents.append(f"[{paper['title']}] {field.capitalize()}: {s.get(field, 'not available')}")
            metadatas.append({**base_meta, "field": field})

        if "match_reason" in paper:
            ids.append(f"{paper['id']}_match_reason")
            documents.append(f"[{paper['title']}] Match to search topic: {paper['match_reason']}")
            metadatas.append({**base_meta, "field": "match_reason"})

        if paper.get("citation_count") is not None:
            reasons_text = " ".join(paper.get("credibility_reasons", []))
            cred_text = (
                f"[{paper['title']}] Credibility: {paper['citation_count']} citations "
                f"(cross-referenced across {paper.get('sources_found', 0)}/3 sources), "
                f"published in {paper.get('venue', 'not specified')}, "
                f"credibility score {paper.get('credibility_score')}/10. Reasoning: {reasons_text}"
            )
        else:
            cred_text = f"[{paper['title']}] Credibility: not found in any of the 3 citation databases checked - citation data unavailable."
        ids.append(f"{paper['id']}_credibility")
        documents.append(cred_text)
        metadatas.append({**base_meta, "field": "credibility"})

    collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
    return len(ids)


# ------------------------------------------------------------ pipeline

def _enrich_papers(client: Groq, papers: list, topic: str, progress=_noop):
    def run_stage(items, fn, label):
        results, done = {}, 0
        progress(f"{label} (0/{len(items)})...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
            futures = {ex.submit(fn, item): idx for idx, item in enumerate(items)}
            for future in concurrent.futures.as_completed(futures):
                idx = futures[future]
                try:
                    results[idx] = (future.result(), None)
                except Exception as e:
                    results[idx] = (None, e)
                done += 1
                progress(f"{label} ({done}/{len(items)})...")
        return [results[i] for i in range(len(items))]

    outcomes = run_stage(papers, lambda p: score_relevance(client, topic, p), "Scoring relevance")
    errors = [err for _, err in outcomes if err is not None]
    if papers and len(errors) == len(papers):
        raise RuntimeError(f"No response from the Groq API on this server. Last error: {errors[-1]}")
    for paper, (verdict, err) in zip(papers, outcomes):
        if err is not None:
            paper["relevance_score"] = 5
            paper["match_reason"] = f"Relevance scoring unavailable ({err})"
        else:
            paper["relevance_score"] = verdict["relevance_score"]
            paper["match_reason"] = verdict["match_reason"]
    return papers


def _finish_papers(client: Groq, top_papers: list, progress=_noop):
    def cred(paper):
        try:
            info = get_credibility_info(paper)
        except Exception:
            info = {"citation_count": None, "sources_found": 0, "has_doi": False,
                    "year": None, "venue": "not specified", "citation_disagreement": None,
                    "citation_counts_by_source": {}}
        return info, score_credibility(info)

    def run(items, fn, label, workers):
        out, done = {}, 0
        progress(f"{label} (0/{len(items)})...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futures = {ex.submit(fn, item): i for i, item in enumerate(items)}
            for future in concurrent.futures.as_completed(futures):
                i = futures[future]
                try:
                    out[i] = (future.result(), None)
                except Exception as e:
                    out[i] = (None, e)
                done += 1
                progress(f"{label} ({done}/{len(items)})...")
        return [out[i] for i in range(len(items))]

    for paper, (res, _) in zip(top_papers, run(top_papers, cred, "Cross-checking credibility", 5)):
        info, scored = res
        paper["citation_count"] = info["citation_count"]
        paper["venue"] = info["venue"]
        paper["credibility_score"] = scored["score"]
        paper["credibility_reasons"] = scored["reasons"]
        paper["sources_found"] = info["sources_found"]

    summaries = run(top_papers, lambda p: summarize_paper(client, p), "Summarizing papers", WORKERS)
    for paper, (summary, err) in zip(top_papers, summaries):
        if err is not None:
            print(f"Summary failed for '{paper['title'][:50]}': {err}")
            paper["summary"] = dict(EMPTY_SUMMARY)
        else:
            paper["summary"] = summary
    return top_papers


def run_search_and_store(topic: str, progress=_noop):
    client = get_client()
    print(f"Searching arXiv for: {topic}")
    progress("Searching arXiv...")
    papers = search_arxiv(topic)
    if not papers:
        raise RuntimeError("arXiv returned no papers for this query. Try different keywords.")
    print(f"Found {len(papers)} papers.")

    _enrich_papers(client, papers, topic, progress)
    papers.sort(key=lambda p: p["relevance_score"], reverse=True)
    top_papers = papers[:TOP_N_PAPERS]

    _finish_papers(client, top_papers, progress)

    progress("Saving results...")
    try:
        count = store_summaries(top_papers)
        print(f"Stored {count} chunks.")
    except Exception as e:
        print(f"WARNING: could not store results for Q&A: {e}")

    print(f"Done: {len(top_papers)} papers for '{topic}'.")
    return top_papers


def is_likely_paper_title(query: str, exact_matches: list) -> bool:
    if not exact_matches:
        return False
    query_words = set(query.lower().split())
    top_match_words = set(exact_matches[0]["title"].lower().split())
    if not query_words:
        return False
    overlap = len(query_words & top_match_words) / len(query_words)
    return overlap >= 0.7


def run_smart_search_and_store(user_input: str, progress=_noop):
    exact_candidates = []
    if len(user_input.split()) >= 4:
        progress("Checking for an exact title match...")
        print(f"Checking if '{user_input}' is an exact paper title...")
        exact_candidates = search_arxiv_exact_title(user_input)

    if is_likely_paper_title(user_input, exact_candidates):
        exact_paper = exact_candidates[0]
        print(f"Found exact match: {exact_paper['title']}")
        client = get_client()

        try:
            verdict = score_relevance(client, user_input, exact_paper)
            exact_paper["relevance_score"] = verdict["relevance_score"]
        except Exception:
            exact_paper["relevance_score"] = 10
        exact_paper["match_reason"] = "Exact title match for your search."
        _finish_papers(client, [exact_paper], progress)

        similar = run_search_and_store(exact_paper["title"], progress)
        similar = [p for p in similar if p["id"] != exact_paper["id"]]
        try:
            store_summaries([exact_paper])
        except Exception as e:
            print(f"WARNING: could not store exact paper: {e}")
        return {"exact_paper": exact_paper, "similar_papers": similar}

    print(f"Treating '{user_input}' as a topic search.")
    return {"exact_paper": None, "similar_papers": run_search_and_store(user_input, progress)}


def query_papers(question: str, titles: list = None) -> str:
    collection = get_collection()
    available = collection.count()
    if available == 0:
        return "No papers are loaded yet (the server may have restarted). Run a search first."

    # The set is small, so send every chunk for the papers being asked about.
    where = {"title": {"$in": titles}} if titles else None
    hits = collection.get(where=where)
    documents, metadatas = hits["documents"], hits["metadatas"]
    if not documents:
        return "Those papers are no longer loaded on the server. Run the search again."

    papers = {}
    for doc, meta in zip(documents, metadatas):
        papers.setdefault(meta["title"], []).append(doc)

    context = "\n\n".join(
        f"=== PAPER: {title} ===\n" + "\n".join(chunks)
        for title, chunks in papers.items()
    )

    client = get_client()
    content = safe_groq_call(
        client, ANSWER_PROMPT.format(question=question, context=context),
        temperature=0.3, label="Answering",
    )
    return re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()


# ---------------------------------------------------------- diagnostics

def diagnose_services() -> dict:
    def chk_arxiv():
        _arxiv_fetch("sign language", 1)

    def chk_groq():
        get_client().chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": "Reply with the word ok."}],
            max_tokens=50,
        )

    def chk_s2():
        requests.get(
            "https://api.semanticscholar.org/graph/v1/paper/arXiv:1706.03762",
            params={"fields": "citationCount"}, headers=_s2_headers(), timeout=8,
        ).raise_for_status()

    def chk_oa():
        requests.get(OPENALEX_API, params=_with_key(OPENALEX_API, {"search": "attention is all you need", "per_page": 1}),
                     timeout=8).raise_for_status()

    def chk_cr():
        requests.get(CROSSREF_API, params={"query.bibliographic": "attention is all you need", "rows": 1},
                     timeout=8).raise_for_status()

    checks = {"arxiv": chk_arxiv, "groq": chk_groq, "semantic_scholar": chk_s2,
              "openalex": chk_oa, "crossref": chk_cr}

    def timed(fn):
        start = time.time()
        try:
            call_with_timeout(fn, 30, "check")
            return {"ok": True, "seconds": round(time.time() - start, 1)}
        except Exception as e:
            return {"ok": False, "seconds": round(time.time() - start, 1),
                    "error": f"{type(e).__name__}: {str(e)[:200]}"}

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        futures = {name: ex.submit(timed, fn) for name, fn in checks.items()}
        report = {name: f.result() for name, f in futures.items()}

    report["config"] = {
        "groq_key_set": bool(os.environ.get("GROQ_API_KEY")),
        "semantic_scholar_key_set": bool(os.environ.get("SEMANTIC_SCHOLAR_API_KEY")),
        "model": LLM_MODEL,
        "python": sys.version.split()[0],
    }
    return report


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print('Usage: python pipe.py search "<topic>"  |  python pipe.py ask "<question>"')
        sys.exit(1)
    command, arg = sys.argv[1], sys.argv[2]
    if command == "search":
        run_smart_search_and_store(arg, progress=print)
    elif command == "ask":
        print("\n" + query_papers(arg))
    else:
        print(f"Unknown command: {command}")
        sys.exit(1)