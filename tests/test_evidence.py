from __future__ import annotations

import numpy as np

from titling.evidence import extract_evidence, split_sentences, verify_spans
from titling.schemas import Evidence


class KeywordClassifier:
    """Rates a narrative expert when it contains 'led', otherwise novice."""

    version = "stub"

    def predict(self, items):
        probabilities = np.array(
            [[0.05, 0.05, 0.85, 0.05] if "led" in text else [0.85, 0.05, 0.05, 0.05] for _, text in items]
        )
        return probabilities, np.ones(len(items))


def test_sentences_are_exact_slices_of_the_text():
    text = "  I led the team.  We shipped on time!\nIt went well"
    spans = split_sentences(text)
    assert [s.text for s in spans] == ["I led the team.", "We shipped on time!", "It went well"]
    assert verify_spans(text, spans)


def test_a_quote_that_is_not_in_the_text_is_rejected():
    text = "I led the migration."
    assert not verify_spans(text, [Evidence(start=0, end=20, text="I led the Migration.")])
    assert not verify_spans(text, [Evidence(start=0, end=99, text=text)])


def test_evidence_is_the_sentence_the_rating_depends_on():
    text = "Our team works in two-week sprints. I led the platform migration. I enjoy the work."
    classifier = KeywordClassifier()
    probabilities, sufficiency = classifier.predict([("programming", text)])
    (spans,) = extract_evidence(classifier, [("programming", text)], [2], probabilities, sufficiency)
    assert [s.text for s in spans] == ["I led the platform migration."]
    assert verify_spans(text, spans)


def test_unrated_narratives_get_no_evidence():
    classifier = KeywordClassifier()
    items = [("programming", "I have worked with programming. It is part of my job.")]
    probabilities, sufficiency = classifier.predict(items)
    assert extract_evidence(classifier, items, [None], probabilities, sufficiency) == [[]]


def test_a_single_sentence_is_its_own_evidence():
    classifier = KeywordClassifier()
    items = [("programming", "I led the platform migration.")]
    probabilities, sufficiency = classifier.predict(items)
    (spans,) = extract_evidence(classifier, items, [2], probabilities, sufficiency)
    assert [s.text for s in spans] == ["I led the platform migration."]


def test_real_model_evidence_is_always_verbatim(assessor, dataset):
    sample = dataset["test"][:60]
    items = [(s.skill_id, s.text) for s in sample]
    for (_, text), assessment in zip(items, assessor.assess_skills(items)):
        assert verify_spans(text, assessment.evidence)
        assert bool(assessment.evidence) == (assessment.level is not None)
