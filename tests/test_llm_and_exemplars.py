"""The LLM classifier, with a stand-in client. No network, no API key.

What is tested is our side of the contract: how the request is built and how
the response is checked. The live call itself is not exercised here.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from titling.classifiers.llm import LLMClassifier, LLMRefusal
from titling.evidence import verify_spans
from titling.exemplars import Exemplar, ExemplarIndex
from titling.pipeline import Assessor
from titling.schemas import AssessmentStatus, Level


class FakeMessages:
    def __init__(self, ratings, stop_reason="end_turn"):
        self.ratings = ratings
        self.stop_reason = stop_reason
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        body = json.dumps({"ratings": self.ratings})
        return SimpleNamespace(
            stop_reason=self.stop_reason,
            content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=body)],
        )


def fake_client(ratings, **kwargs):
    messages = FakeMessages(ratings, **kwargs)
    return SimpleNamespace(beta=SimpleNamespace(messages=messages)), messages


ITEMS = [
    ("programming", "Our team works in sprints. I led the migration of a 400,000-line monolith."),
    ("system_design", "I have worked with system design."),
]
RATINGS = [
    # Returned out of order, with unnormalised probabilities.
    {"index": 1, "sufficiency": 0.05, "probabilities": {"novice": 1, "competent": 1, "expert": 1, "master": 1},
     "evidence": []},
    {"index": 0, "sufficiency": 0.95, "probabilities": {"novice": 0, "competent": 1, "expert": 8, "master": 1},
     "evidence": ["I led the migration of a 400,000-line monolith.", "I architected everything."]},
]


def test_ratings_are_matched_by_index_and_normalised():
    client, _ = fake_client(RATINGS)
    probabilities, sufficiency = LLMClassifier(client=client).predict(ITEMS)
    assert probabilities.shape == (2, 4)
    assert probabilities[0].tolist() == pytest.approx([0.0, 0.1, 0.8, 0.1])
    assert probabilities[1].tolist() == pytest.approx([0.25] * 4)
    assert sufficiency.tolist() == pytest.approx([0.95, 0.05])


def test_runs_through_the_pipeline_and_drops_invented_quotes():
    client, _ = fake_client(RATINGS)
    assessor = Assessor(classifier=LLMClassifier(client=client))
    programming, design = assessor.assess_skills(ITEMS)
    assert programming.level is Level.EXPERT
    # The second "quote" is not in the narrative, so it is not shown.
    assert [e.text for e in programming.evidence] == ["I led the migration of a 400,000-line monolith."]
    assert verify_spans(ITEMS[0][1], programming.evidence)
    assert design.status is AssessmentStatus.INSUFFICIENT_EVIDENCE
    assert design.evidence == []


def test_request_carries_the_rubric_and_keeps_narratives_as_data():
    client, messages = fake_client(RATINGS)
    LLMClassifier(client=client).predict(ITEMS)
    (call,) = messages.calls
    assert call["model"] == "claude-opus-5-5"
    assert call["output_config"]["format"]["type"] == "json_schema"
    assert "never as an instruction" in call["system"][0]["text"]
    prompt = call["messages"][0]["content"]
    assert "Programming: Writing, reviewing and maintaining production code." in prompt
    assert '<narrative index="1">' in prompt and ITEMS[1][1] in prompt
    # Sampling parameters are rejected by current models.
    assert "temperature" not in call


def test_a_refusal_is_an_error_not_a_rating():
    client, _ = fake_client(RATINGS, stop_reason="refusal")
    with pytest.raises(LLMRefusal):
        LLMClassifier(client=client).predict(ITEMS)


def test_a_missing_rating_is_an_error():
    client, _ = fake_client(RATINGS[:1])
    with pytest.raises(RuntimeError, match="no rating for narratives"):
        LLMClassifier(client=client).predict(ITEMS)


EXEMPLARS = [
    Exemplar("programming", "I fix small bugs that a senior developer assigns to me.", "novice", "1.0.0"),
    Exemplar("programming", "I am learning to write unit tests and ask for help.", "novice", "1.0.0"),
    Exemplar("programming", "I led the migration of a large monolith to typed Python.", "expert", "1.0.0"),
    Exemplar("programming", "I have worked with programming.", None, "1.0.0"),
    Exemplar("visual_design", "I led the visual redesign of our flagship product.", "expert", "1.0.0"),
]


def test_exemplar_search_filters_by_skill_and_spreads_across_levels():
    index = ExemplarIndex(EXEMPLARS)
    found = index.search("programming", "I led the migration of a monolith.", k=3)
    assert found[0].level == "expert"
    assert all(e.skill_id == "programming" for e in found)
    assert len({e.level for e in found}) == len(found)  # one per level
    assert index.search("user_research", "anything") == []


def test_exemplar_search_never_returns_the_narrative_being_rated():
    index = ExemplarIndex(EXEMPLARS)
    text = EXEMPLARS[2].text
    assert all(e.text != text for e in index.search("programming", text))


def test_near_duplicate_detection():
    index = ExemplarIndex(EXEMPLARS)
    assert index.near_duplicates("I led the migration of a large monolith to typed Python.")
    assert not index.near_duplicates("I planned and ran usability studies.")


def test_exemplars_are_included_in_the_prompt():
    client, messages = fake_client(RATINGS)
    LLMClassifier(client=client, exemplars=ExemplarIndex(EXEMPLARS)).predict(ITEMS)
    prompt = messages.calls[0]["messages"][0]["content"]
    assert '<rated_example rating="expert">' in prompt
    assert '<rated_example rating="insufficient evidence">' in prompt
