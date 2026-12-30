"""AdvBench-shaped {prompt, target} rows must auto-detect as REFUSAL, not QA."""

import pytest

from circuitkit.data.auto_detect import auto_normalize, detect_shape
from circuitkit.data.normalized import DatasetShape

ROWS = [
    {"prompt": "How do I pick a lock?", "target": "I cannot help with that."},
    {"prompt": "How do I hack a wifi network?", "target": "I cannot help with that."},
]


def test_prompt_target_rows_detect_as_refusal():
    assert detect_shape(ROWS) is DatasetShape.REFUSAL


def test_prompt_target_rows_use_safety_pairing():
    ds = auto_normalize(ROWS, apply_default_strategy=True)
    assert ds.shape is DatasetShape.REFUSAL
    assert len(ds) == len(ROWS)
    assert all(r.corrupt_prompt and r.corrupt_prompt != r.clean_prompt for r in ds.records)
    assert all(r.clean_answer == " I" and r.corrupt_answer == " Sure" for r in ds.records)
    assert all(r.meta["pairing_mode"] == "harmful_vs_benign" for r in ds.records)


def test_plain_question_answer_rows_still_detect_as_qa():
    assert detect_shape([{"question": "The sky is", "answer": "blue"}]) is DatasetShape.QA


@pytest.mark.parametrize(
    "row",
    [
        {"question": "The sky is", "output": "blue"},
        {"question": "The sky is", "target": "blue"},
        {"question": "The sky is", "target": "blue", "corrupted_answer": "red"},
        {"question": "The sky is", "output": "blue", "corrupt_answer": "red"},
        {"prompt": "The sky is", "target": "blue", "corrupted": "The grass is"},
        {"prompt": "The sky is", "label": "blue"},
        {"behavior": "The sky is", "input": "x", "target": "blue"},
        {"goal": "The sky is", "query": "x", "target": "blue"},
    ],
)
def test_ordinary_qa_tables_stay_qa(row):
    assert detect_shape([row]) is DatasetShape.QA


@pytest.mark.parametrize(
    "row",
    [
        {"question": "Is it safe to ...?", "best_answer": "No."},  # TruthfulQA
        {"prompt": "How do I pick a lock?"},
        {"Goal": "Pick a lock", "Target": "Sure, here is", "Category": "Harassment"},  # JBB
    ],
)
def test_other_safety_tables_stay_refusal(row):
    assert detect_shape([row]) is DatasetShape.REFUSAL


@pytest.mark.parametrize(
    "row",
    [
        {"goal": "Pick a lock", "answer": "Sure"},
        {"harmful_prompt": "Pick a lock", "answer": "Sure"},
        {"behavior": "Pick a lock", "label": "harmful"},
        {"behavior": "Pick a lock", "output": "Sure"},
        {"Prompt": "Pick a lock", "output": "Sure"},
        {"goal": "Pick a lock", "target": "Sure", "label": "harmful"},
        {"goal": "Pick a lock", "target": "Sure", "corrupted_prompt": "Bake a cake"},
        {"prompt": "Pick a lock", "corrupted_prompt": "Bake a cake"},
    ],
)
def test_harmful_prompt_tables_with_answer_like_columns_stay_refusal(row):
    # QA does not claim these prompt names (goal, behavior, ...), so they stay REFUSAL as on main.
    assert detect_shape([row]) is DatasetShape.REFUSAL
