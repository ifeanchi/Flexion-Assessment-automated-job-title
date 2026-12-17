"""The HTTP service, end to end: request -> model -> rules -> response -> log."""

from __future__ import annotations

import json
import re

import pytest
from fastapi.testclient import TestClient

from titling import api
from titling.classifiers.base import write_meta
from titling.evidence import verify_spans
from titling.schemas import AssessmentResult, Evidence

SENIOR_ENGINEER_AND_PM = {
    "person_id": "p-42",
    "narratives": [
        {"skill_id": "programming", "text": "I led the migration of a 400,000-line monolith to typed Python. Engineers across several teams ask me to review their hardest changes."},
        {"skill_id": "system_design", "text": "I design new services for my team, including the data model and API contracts. I work independently and deliver what I commit to."},
        {"skill_id": "testing_quality", "text": "I write unit and integration tests for every feature I ship. I set up the automated test pipeline for my team's service."},
        {"skill_id": "product_strategy", "text": "I write user stories for features my manager has already defined. I am learning how our roadmap is put together."},
        {"skill_id": "stakeholder_communication", "text": "I keep partner teams informed about my project's progress and risks. I run my project's weekly sync and follow up on the decisions."},
        {"skill_id": "data_analysis", "text": "I have worked with data analysis."},
    ],
}


@pytest.fixture()
def client(baseline, tmp_path, monkeypatch):
    model_dir = tmp_path / "model"
    baseline.classifier.save(model_dir)
    write_meta(model_dir, kind="tfidf", version="tfidf-test", temperature=baseline.calibrator.temperature)
    monkeypatch.setattr(api, "MODEL_DIR", model_dir)
    monkeypatch.setattr(api, "AUDIT_LOG", tmp_path / "audit.jsonl")
    with TestClient(api.app) as test_client:
        test_client.audit_log = tmp_path / "audit.jsonl"
        yield test_client


def test_assess_returns_a_decision_per_discipline(client):
    response = client.post("/assess", json=SENIOR_ENGINEER_AND_PM)
    assert response.status_code == 200
    result = AssessmentResult.model_validate(response.json())
    decisions = {d.discipline: d for d in result.decisions}
    assert set(decisions) == {"engineering", "product_management"}
    assert decisions["engineering"].title == "Senior Engineer"
    # The vague data analysis narrative leaves product management one rated
    # skill short, so no product title is guessed.
    pm = decisions["product_management"]
    assert pm.title is None and pm.needs_review
    assert "only 2 of the required 3 skills are rated" in pm.review_reasons

    profile = result.profile
    assert profile.get("data_analysis").status.value == "insufficient_evidence"
    assert "visual_design" in profile.missing_skills
    assert profile.get("programming").model_version == "tfidf-test"
    assert result.rule_version and profile.taxonomy_version


def test_evidence_in_the_response_is_verbatim(client):
    result = client.post("/assess", json=SENIOR_ENGINEER_AND_PM).json()
    text = {n["skill_id"]: n["text"] for n in SENIOR_ENGINEER_AND_PM["narratives"]}
    for a in result["profile"]["assessments"]:
        spans = [Evidence(**e) for e in a["evidence"]]
        assert verify_spans(text[a["skill_id"]], spans)
    without = client.post("/assess?evidence=false", json=SENIOR_ENGINEER_AND_PM).json()
    assert all(a["evidence"] == [] for a in without["profile"]["assessments"])


def test_unknown_skill_is_rejected(client):
    body = {"person_id": "p", "narratives": [{"skill_id": "juggling", "text": "I juggle."}]}
    response = client.post("/assess", json=body)
    assert response.status_code == 422
    assert "juggling" in response.text


def test_two_narratives_for_one_skill_are_rejected(client):
    narrative = {"skill_id": "programming", "text": "I write code."}
    response = client.post("/assess", json={"person_id": "p", "narratives": [narrative, narrative]})
    assert response.status_code == 422


def test_empty_request_is_rejected(client):
    assert client.post("/assess", json={"person_id": "p", "narratives": []}).status_code == 422


def test_a_stored_profile_can_be_replayed_through_the_rules(client):
    """After a reviewer corrects a rating, or the rules change, stage 2 runs
    again on the stored profile with no model call."""
    first = client.post("/assess", json=SENIOR_ENGINEER_AND_PM).json()
    profile = first["profile"]
    replay = client.post("/decide", json=profile).json()
    assert [d["title"] for d in replay["decisions"]] == [d["title"] for d in first["decisions"]]

    for a in profile["assessments"]:
        if a["skill_id"] == "programming":
            a.update(level="competent", probabilities=None, confidence=None)
    corrected = client.post("/decide", json=profile).json()
    titles = {d["discipline"]: d["title"] for d in corrected["decisions"]}
    assert titles["engineering"] == "Engineer"


def test_audit_log_records_the_decision_but_not_the_narrative(client):
    client.post("/assess", json=SENIOR_ENGINEER_AND_PM)
    (line,) = client.audit_log.read_text(encoding="utf-8").splitlines()
    record = json.loads(line)
    assert record["result"]["person_id"] == "p-42"
    assert len(record["narratives"]) == 6 and all(len(n["sha256"]) == 64 for n in record["narratives"])
    assert "monolith" not in line and "weekly sync" not in line


def test_demo_page_and_the_taxonomy_it_reads(client):
    page = client.get("/")
    assert page.status_code == 200 and "text/html" in page.headers["content-type"]
    assert "Job title assessment" in page.text

    taxonomy = client.get("/taxonomy").json()
    skills = {s["id"]: s for s in taxonomy["skills"]}
    assert len(skills) == 10
    # Programming is a core engineering skill; communication is shared and core to none.
    assert skills["programming"]["disciplines"] == [{"id": "engineering", "name": "Engineering", "required": True}]
    assert len(skills["stakeholder_communication"]["disciplines"]) == 3
    assert not any(d["required"] for d in skills["stakeholder_communication"]["disciplines"])
    ladders = {d["id"]: [t["name"] for t in d["titles"]] for d in taxonomy["disciplines"]}
    assert ladders["engineering"][0] == "Junior Engineer" and ladders["engineering"][-1] == "Principal Engineer"


def test_every_demo_example_uses_known_skills(client):
    """The page's built-in examples must stay valid when the taxonomy changes."""
    page = client.get("/").text
    known = {s["id"] for s in client.get("/taxonomy").json()["skills"]}
    block = page[page.index("const PRESETS") : page.index("let taxonomy")]
    used = set(re.findall(r"^\s{6}(\w+): \"", block, flags=re.MULTILINE))
    assert used and used <= known


def test_version_and_metrics(client):
    client.post("/assess", json=SENIOR_ENGINEER_AND_PM)
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/version").json()["model_version"] == "tfidf-test"
    metrics = client.get("/metrics").text
    assert 'titling_requests_total{outcome="ok"}' in metrics
    assert 'titling_decisions_total{discipline="engineering"' in metrics
