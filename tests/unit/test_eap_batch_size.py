"""EAP scores do not depend on how the examples are split into batches (#54)."""

import pytest
import torch
from torch.utils.data import DataLoader

from circuitkit.backends.eap.attribute import attribute
from circuitkit.backends.eap.attribute_node import attribute_node
from circuitkit.backends.eap.eap_utils import collate_EAP
from circuitkit.backends.eap.graph import Graph

CLEAN = ["The cat sat on the", "The dog ran to the", "A man went to the",
         "The sun is in the", "A bird sat on the", "The boy ran to the"]
CORRUPTED = CLEAN[1:] + CLEAN[:1]


@pytest.fixture(scope="module")
def model():
    from transformer_lens import HookedTransformer, HookedTransformerConfig
    from transformers import AutoTokenizer

    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained("gpt2")
    cfg = HookedTransformerConfig(
        n_layers=2, n_heads=2, d_model=32, d_head=16, d_mlp=64, n_ctx=32,
        d_vocab=tok.vocab_size, act_fn="gelu", normalization_type="LN", device="cpu",
    )
    m = HookedTransformer(cfg)
    m.set_tokenizer(tok)
    m.cfg.use_attn_result = True
    m.cfg.use_split_qkv_input = True
    m.cfg.use_hook_mlp_in = True
    return m


def _metric(logits, clean_logits, input_lengths, label):
    rows = torch.arange(len(logits))
    return logits[rows, input_lengths - 1][rows, label].mean()


def _loader(batch_size):
    data = [(c, k, i) for i, (c, k) in enumerate(zip(CLEAN, CORRUPTED))]
    return DataLoader(data, batch_size=batch_size, collate_fn=collate_EAP)


@pytest.mark.parametrize(
    "method",
    ["EAP", "EAP-IG-inputs", "EAP-IG-activations", "clean-corrupted", "relp", "atp-gd", "eap-gp", "peap"],
)
def test_node_scores_do_not_depend_on_batch_size(model, method):
    def scores(batch_size):
        graph = Graph.from_model(model, node_scores=True)
        attribute_node(model, graph, _loader(batch_size), _metric, method=method, quiet=True)
        return graph.nodes_scores.nan_to_num()

    one = scores(1)
    assert one.abs().sum() > 0
    for batch_size in (3, 4):  # 4 leaves a short last batch
        assert torch.allclose(scores(batch_size), one, rtol=1e-3, atol=1e-6), batch_size


def test_edge_scores_do_not_depend_on_batch_size(model):
    def scores(batch_size):
        graph = Graph.from_model(model)
        attribute(model, graph, _loader(batch_size), _metric, method="EAP", quiet=True)
        return graph.scores.clone()

    one = scores(1)
    assert one.abs().sum() > 0
    assert torch.allclose(scores(4), one, rtol=1e-3, atol=1e-6)
