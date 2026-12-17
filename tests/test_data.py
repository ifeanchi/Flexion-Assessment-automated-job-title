"""Checks on the dataset itself. Leakage here would make every metric a lie."""

from __future__ import annotations

from titling.data.fragments import ACTIVITIES, GENERIC
from titling.data.synthetic import LEVEL_NAMES, TRAIN_POOL, terse
from titling.evaluate import true_assessment


def test_no_person_appears_in_more_than_one_split(dataset):
    people = {split: {s.person_id for s in rows} for split, rows in dataset.items()}
    assert not people["train"] & people["val"]
    assert not people["train"] & people["test"]
    assert not people["val"] & people["test"]


def test_held_out_sentences_never_reach_training(dataset):
    held_out = [s for pools in ACTIVITIES.values() for pool in pools.values() for s in pool[TRAIN_POOL:]]
    held_out += [s for pool in GENERIC.values() for s in pool[TRAIN_POOL:]]
    train_text = " ".join(s.text for s in dataset["train"])
    for sentence in held_out:
        assert sentence not in train_text
        assert terse(sentence) not in train_text
    # ...and they do reach the test set, or the check above proves nothing.
    test_text = " ".join(s.text for s in dataset["test"])
    assert sum(sentence in test_text for sentence in held_out) > len(held_out) * 0.8


def test_labels_are_consistent(dataset, taxonomy):
    for rows in dataset.values():
        for s in rows:
            assert s.skill_id in taxonomy.skills
            assert s.sufficient == (s.level is not None)
            assert s.level is None or s.level in LEVEL_NAMES
            assert s.text.strip()
            true_assessment(s)  # must satisfy the contract


def test_every_level_and_the_unrateable_class_are_represented(dataset):
    for rows in dataset.values():
        levels = {s.level for s in rows}
        assert levels == {None, *LEVEL_NAMES}


def test_every_skill_has_a_full_sentence_pool(taxonomy):
    assert set(ACTIVITIES) == set(taxonomy.skills)
    for pools in ACTIVITIES.values():
        assert list(pools) == LEVEL_NAMES
        for pool in pools.values():
            assert len(pool) == 6 and len(set(pool)) == 6
