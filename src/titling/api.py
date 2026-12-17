"""HTTP service.

    MODEL_DIR=artifacts/champion uvicorn titling.api:app

    http://127.0.0.1:8000/        demo page
    http://127.0.0.1:8000/docs    interactive API reference

One request carries all of a person's narratives, and they go to the model as a
single batch. Splitting a person into forty requests would multiply network and
scheduling overhead for no benefit.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import FileResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from .pipeline import Assessor, UnknownSkillError
from .schemas import AssessmentRequest, AssessmentResult, SkillProfile

MODEL_DIR = Path(os.environ.get("MODEL_DIR", "artifacts/champion"))
AUDIT_LOG = Path(os.environ.get("AUDIT_LOG", "logs/predictions.jsonl"))
STATIC = Path(__file__).parent / "static"

REQUESTS = Counter("titling_requests_total", "Assessment requests", ["outcome"])
LATENCY = Histogram(
    "titling_request_seconds", "End-to-end assessment latency",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5),
)
NARRATIVES = Histogram(
    "titling_narratives_per_request", "Narratives per request", buckets=(1, 2, 5, 10, 20, 40, 60)
)
# The distributions below are what drift monitoring watches. A shift in the mix
# of predicted levels, or in how often people are sent to review, is the first
# sign that the inputs or the model have changed.
LEVELS_PREDICTED = Counter("titling_skill_ratings_total", "Skill ratings by outcome", ["rating"])
DECISIONS = Counter("titling_decisions_total", "Title decisions", ["discipline", "route"])

state: dict = {}
# One inference at a time per process. Batching across concurrent requests is
# the inference server's job in production, not this process's.
inference_lock = threading.Lock()
log_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not (MODEL_DIR / "meta.json").exists():
        raise RuntimeError(
            f"no model at {MODEL_DIR}. Train one with `python -m titling.train --model tfidf` "
            "or set MODEL_DIR."
        )
    state["assessor"] = Assessor.from_artifact(MODEL_DIR)
    yield
    state.clear()


app = FastAPI(title="Job title assessment", version="0.1.0", lifespan=lifespan)


def _audit(request: AssessmentRequest | None, result: AssessmentResult, seconds: float) -> None:
    """Append the decision to the audit log.

    Narrative text is not logged, only a hash and a length. The log can then be
    kept for a long time and read by more people than the narratives can.
    """
    record = {
        "ts": time.time(),
        "seconds": round(seconds, 4),
        "narratives": [
            {"skill_id": n.skill_id, "sha256": hashlib.sha256(n.text.encode()).hexdigest(), "chars": len(n.text)}
            for n in (request.narratives if request else [])
        ],
        "result": result.model_dump(mode="json", exclude={"profile": {"assessments": {"__all__": {"evidence"}}}}),
    }
    with log_lock:
        AUDIT_LOG.parent.mkdir(parents=True, exist_ok=True)
        with AUDIT_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")


def _observe(result: AssessmentResult) -> None:
    for a in result.profile.assessments:
        LEVELS_PREDICTED.labels(a.level.value if a.level else a.status.value).inc()
    for d in result.decisions:
        DECISIONS.labels(d.discipline, "review" if d.needs_review else "auto").inc()


@app.post("/assess", response_model=AssessmentResult)
def assess(request: AssessmentRequest, evidence: bool = True) -> AssessmentResult:
    started = time.perf_counter()
    try:
        with inference_lock:
            result = state["assessor"].assess(request, with_evidence=evidence)
    except UnknownSkillError as error:
        REQUESTS.labels("rejected").inc()
        raise HTTPException(status_code=422, detail=str(error)) from error
    seconds = time.perf_counter() - started
    REQUESTS.labels("ok").inc()
    LATENCY.observe(seconds)
    NARRATIVES.observe(len(request.narratives))
    _observe(result)
    _audit(request, result, seconds)
    return result


@app.post("/decide", response_model=AssessmentResult)
def decide(profile: SkillProfile) -> AssessmentResult:
    """Stage 2 only: apply the current title rules to an existing skill profile.

    Used to replay stored profiles after a rule change, and to put a reviewer's
    corrected ratings through the rules. No model is called.
    """
    started = time.perf_counter()
    result = state["assessor"].decide(profile)
    _observe(result)
    _audit(None, result, time.perf_counter() - started)
    return result


@app.get("/", include_in_schema=False)
def demo() -> FileResponse:
    """A single-page demo: write narratives, see ratings, titles and review reasons."""
    return FileResponse(STATIC / "demo.html", media_type="text/html")


@app.get("/taxonomy")
def taxonomy() -> dict:
    """The skill areas and title ladders in force, for clients that render a form."""
    assessor: Assessor = state["assessor"]
    disciplines = list(assessor.ladders.disciplines.values())
    return {
        "taxonomy_version": assessor.taxonomy.version,
        "rule_version": assessor.ladders.version,
        "level_definitions": assessor.taxonomy.level_definitions,
        "skills": [
            {
                "id": skill.id,
                "name": skill.name,
                "rubric": skill.rubric,
                "disciplines": [
                    {"id": d.id, "name": d.name, "required": skill.id in d.required_skills}
                    for d in disciplines
                    if skill.id in d.skills
                ],
            }
            for skill in assessor.taxonomy.skills.values()
        ],
        "disciplines": [
            {
                "id": d.id,
                "name": d.name,
                "required_skills": list(d.required_skills),
                "minimum_assessed": d.minimum_assessed,
                "titles": [{"id": rung.id, "name": rung.name} for rung in d.rungs],
            }
            for d in disciplines
        ],
    }


@app.get("/version")
def version() -> dict:
    assessor: Assessor = state["assessor"]
    return {
        "model_version": assessor.classifier.version,
        "temperature": assessor.calibrator.temperature,
        "taxonomy_version": assessor.taxonomy.version,
        "rule_version": assessor.ladders.version,
    }


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok"}


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
