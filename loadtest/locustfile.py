"""Load test for the assessment API.

    uvicorn titling.api:app                       # in one terminal
    locust -f loadtest/locustfile.py --headless -u 20 -r 5 -t 30s \
        --host http://127.0.0.1:8000 --csv loadtest/results

Each simulated user submits one person's narratives per request. Most requests
replay a person from the synthetic test set (about five narratives); some submit
a narrative for every skill in the taxonomy, the largest request the prototype
accepts. With the real 40-skill taxonomy that worst case is four times larger.
"""

from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path

from locust import HttpUser, between, task

from titling.data.synthetic import load
from titling.taxonomy import load_taxonomy

DATA = Path(__file__).resolve().parents[1] / "data"
SKILLS = list(load_taxonomy().skills)


def _load() -> tuple[list[list[dict]], dict[str, list[str]]]:
    people: dict[str, list[dict]] = defaultdict(list)
    by_skill: dict[str, list[str]] = defaultdict(list)
    for sample in load("test", DATA):
        people[sample.person_id].append({"skill_id": sample.skill_id, "text": sample.text})
        by_skill[sample.skill_id].append(sample.text)
    return list(people.values()), by_skill


PEOPLE, BY_SKILL = _load()


class Applicant(HttpUser):
    wait_time = between(0.1, 0.5)

    @task(7)
    def typical_profile(self):
        body = {"person_id": "load", "narratives": random.choice(PEOPLE)}
        self.client.post("/assess", json=body, name="/assess (typical)")

    @task(2)
    def every_skill(self):
        narratives = [{"skill_id": s, "text": random.choice(BY_SKILL[s])} for s in SKILLS]
        self.client.post("/assess", json={"person_id": "load", "narratives": narratives}, name="/assess (every skill)")

    @task(1)
    def health(self):
        self.client.get("/healthz")
