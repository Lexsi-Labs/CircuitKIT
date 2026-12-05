"""Registered safety tasks keep the dataset's ``templated`` flag (#58).

Without it the task prepends a second BOS to prompts that a chat template has
already rendered with one.
"""

import pytest


@pytest.mark.parametrize("templated", [True, False])
def test_register_passes_templated_to_the_task(monkeypatch, templated):
    datasets = pytest.importorskip("datasets")
    from circuitkit.data import normalized_task
    from circuitkit.data.adapters import safety_prompt
    from circuitkit.tasks import registry, safety_datasets

    class _Records:
        meta = {"templated": templated}
        fully_paired = True

        def __len__(self):
            return 1

    class _Stream:
        def take(self, n):
            return []

    seen = {}
    monkeypatch.setattr(datasets, "load_dataset", lambda *a, **k: _Stream())
    monkeypatch.setattr(safety_prompt.SafetyPromptAdapter, "adapt", lambda self, raw, **k: _Records())
    monkeypatch.setattr(normalized_task, "NormalizedTaskSpec", lambda ds, **kw: seen.update(kw))
    monkeypatch.setattr(registry, "is_task_registered", lambda name: False)
    monkeypatch.setattr(registry, "register_task", lambda spec: None)

    safety_datasets._register("org/name", None, "train", "t58", max_records=1)

    assert seen["templated"] is templated
