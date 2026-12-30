"""IOI data on a GPT-NeoX/Pythia-style tokenizer (offline, CPU, no weights).

Two properties of that tokenizer broke the ``ioi`` task on EleutherAI/pythia-160m
("end_idx 17 is outside a row of 16"):

* a doubled space is its own multi-space piece and the name after it loses its
  space, so ``"  Jamie"`` is not ``" Jamie"``; the answer ids were taken from the
  doubled-space text and never matched the name in the prompt;
* some names split into two pieces, which makes the clean and corrupted rows
  differ in length, so the answer position found in one row is wrong in the other.

The fake below reproduces both with a regex tokenizer: pieces are
``<2+ spaces>``, ``<optional space>letters`` or one punctuation mark, and names
longer than six letters split in two.
"""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest
import torch

from circuitkit.data.task_data.tasks.ioi.ioi_dataset import NAMES
from circuitkit.data.task_data.tasks.ioi.utils import get_ioi_data_only
from circuitkit.tasks.specs import prompt_text_before_answer

_PIECE = re.compile(r"\s{2,}|\s?[A-Za-z]+|[^\sA-Za-z]")
_PAD, _BOS = 0, 1


class NeoXStyleTokenizer:
    bos_token = "<bos>"
    bos_token_id = _BOS
    eos_token_id = _BOS
    pad_token_id = _PAD
    name_or_path = "fake/neox-style"

    def __init__(self):
        self._ids = {}
        self._words = {}

    def _pieces(self, text):
        out = []
        for piece in _PIECE.findall(text):
            word = piece.strip()
            if len(word) > 6 and word[0].isupper():
                cut = len(piece) - len(word) + 4
                out += [piece[:cut], piece[cut:]]
            else:
                out.append(piece)
        return out

    def _id(self, piece):
        if piece not in self._ids:
            self._ids[piece] = len(self._ids) + 2
            self._words[self._ids[piece]] = piece
        return self._ids[piece]

    def encode(self, text, add_special_tokens=True):
        if text.startswith(self.bos_token):
            return [_BOS] + self.encode(text[len(self.bos_token) :])
        return [self._id(p) for p in self._pieces(text)]

    def decode(self, ids, **_):
        ids = ids.tolist() if hasattr(ids, "tolist") else ids
        ids = [ids] if isinstance(ids, int) else ids
        return "".join("" if i in (_PAD, _BOS) else self._words[i] for i in ids)

    def __len__(self):
        return len(self._ids) + 2

    def tokenize(self, text):
        return self._pieces(text)

    def __call__(self, texts, padding=False, return_tensors=None, **_):
        rows = [self.encode(t) for t in ([texts] if isinstance(texts, str) else texts)]
        width = max(map(len, rows))
        ids = [r + [_PAD] * (width - len(r)) for r in rows]
        ids = torch.tensor(ids) if return_tensors == "pt" else ids
        out = _Encoding(input_ids=ids)
        return out if not isinstance(texts, str) or return_tensors else _Encoding(input_ids=ids[0])


class _Encoding(dict):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.__dict__.update(kw)


class NeoXStyleModel:
    def __init__(self):
        self.tokenizer = NeoXStyleTokenizer()
        self.cfg = SimpleNamespace(model_name="fake/neox-style", device="cpu")

    def to_tokens(self, text, prepend_bos=True, **_):
        texts = [text] if isinstance(text, str) else text
        texts = [self.tokenizer.bos_token + t if prepend_bos else t for t in texts]
        return torch.tensor(self.tokenizer(texts).input_ids)

    def to_string(self, ids):
        return self.tokenizer.decode(ids)


def test_fake_tokenizer_has_both_neox_traits():
    tok = NeoXStyleTokenizer()
    assert tok.encode("  Mary")[-1] != tok.encode(" Mary")[-1]
    split = [n for n in NAMES if len(tok.encode(" " + n)) > 1]
    assert split and len(split) < len(NAMES)


@pytest.mark.parametrize("seed", range(5))
def test_ioi_rows_cut_at_the_answer_position(seed):
    model = NeoXStyleModel()
    n = 16
    data = get_ioi_data_only(n, "cpu", model, seed=seed)
    for i in range(n):
        end = int(data["end_idxs"][i])
        label = int(data["validation_labels"][i])
        # the answer id is the id of the name in the prompt, right after the cut
        assert int(data["validation_data"][i][end + 1]) == label
        for key in ("validation_data", "validation_patch_data"):
            cut = prompt_text_before_answer(model, data[key][i], end)
            assert cut.endswith(" to"), (key, i, cut)
