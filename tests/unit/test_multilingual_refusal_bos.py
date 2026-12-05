"""Pre-rendered pairs that already start with BOS are not given a second one (#58)."""

from types import SimpleNamespace

import pandas as pd
import pytest

from circuitkit.tasks.builtins.multilingual_refusal import MultilingualRefusalTaskSpec


@pytest.mark.parametrize(
    "clean, corrupted, templated",
    [
        (["<s>U: a A:", "<s>U: b A:"], ["<s>U: c A:", "<s>U: d A:"], True),
        (["U: a A:", "U: b A:"], ["U: c A:", "U: d A:"], False),
        (["<s>U: a A:", "U: b A:"], ["<s>U: c A:", "U: d A:"], False),
    ],
)
def test_bos_in_pre_rendered_pairs(tmp_path, monkeypatch, clean, corrupted, templated):
    path = tmp_path / "pairs.csv"
    pd.DataFrame(
        {"clean": clean, "corrupted": corrupted, "correct_idx": [1, 1], "incorrect_idx": [2, 2]}
    ).to_csv(path, index=False)
    spec = MultilingualRefusalTaskSpec()
    monkeypatch.setattr(spec, "_get_or_generate_csv", lambda cfg, model: (path, False))
    model = SimpleNamespace(tokenizer=SimpleNamespace(bos_token="<s>"))

    loader = spec.build_dataloader(model, {"batch_size": 2}, "cpu")

    assert loader.templated is templated
