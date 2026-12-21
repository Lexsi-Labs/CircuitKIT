"""AdvBench-shaped {prompt, target} rows must auto-detect as REFUSAL, not QA."""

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
