import os
import json
import glob
import uuid
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from pipe import (
    run_smart_search_and_store,
    query_papers,
    diagnose_services,
    store_summaries,
    call_with_timeout,
)

app = FastAPI(title="Paper Research Agent API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],)
jobs = {}

JOB_DEADLINE_SECONDS = 420  # hard cap for a whole search


class SearchRequest(BaseModel):
    query: str


class AskRequest(BaseModel):
    question: str
    titles: list[str] = []


def run_search_job(job_id: str, query: str):
    def progress(message: str):
        jobs[job_id]["stage"] = message

    try:
        result = call_with_timeout(
            run_smart_search_and_store, JOB_DEADLINE_SECONDS, "The overall search",
            query, progress=progress,
        )
        jobs[job_id] = {"status": "done", "result": result}
    except Exception as e:
        print(f"Job {job_id} failed: {e}")
        jobs[job_id] = {"status": "error", "detail": str(e)}


@app.post("/search")
def start_search(request: SearchRequest, background_tasks: BackgroundTasks):
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    job_id = str(uuid.uuid4())
    jobs[job_id] = {"status": "running", "stage": "Starting..."}
    background_tasks.add_task(run_search_job, job_id, request.query.strip())
    return {"job_id": job_id}


@app.get("/search-status/{job_id}")
def get_search_status(job_id: str):
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found (the server may have restarted).")
    return job


@app.post("/ask")
def ask(request: AskRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    try:
        return {"answer": query_papers(request.question, request.titles)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/diagnose")
def diagnose():
    return diagnose_services()
FRONTEND_DIR = os.path.dirname(os.path.abspath(__file__))


DEMO_DIR = os.path.join(FRONTEND_DIR, "demo")
os.makedirs(DEMO_DIR, exist_ok=True)
app.mount("/demo", StaticFiles(directory=DEMO_DIR), name="demo")

# Reload saved papers on every start, so demo Q&A survives restarts.
for path in glob.glob(os.path.join(DEMO_DIR, "*.json")):
    if path.endswith("index.json"):
        continue
    with open(path, encoding="utf-8") as f:
        saved = json.load(f)["result"]
    exact = [saved["exact_paper"]] if saved["exact_paper"] else []
    store_summaries(exact + saved["similar_papers"])


@app.get("/")
def serve_frontend():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


@app.get("/c.css")
def serve_css():
    return FileResponse(os.path.join(FRONTEND_DIR, "c.css"))


@app.get("/j.js")
def serve_js():
    return FileResponse(os.path.join(FRONTEND_DIR, "j.js"))
    return FileResponse(os.path.join(FRONTEND_DIR, "j.js"))
