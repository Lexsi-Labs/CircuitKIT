"""faithfulness scores the circuit's own node set, not the same number of lowest-scored nodes (#55)."""

import torch

from circuitkit.api import _reconstruct_circuit_graph

CFG = {"n_layers": 4, "n_heads": 4, "d_model": 64, "d_mlp": 128}
NAMES = [f"A{layer}.{head}" for layer in range(4) for head in range(4)] + [f"MLP {i}" for i in range(4)]
# high scores on purpose: selecting by count would remove other nodes
SCORES = {name: float(i + 1) for i, name in enumerate(NAMES)}
PRUNED = ["A2.1", "A3.3", "MLP 2"]


def _kept(graph):
    return {
        name
        for name, node in graph.nodes.items()
        if name not in ("input", "logits") and bool(node.in_graph)
    }


def _graph_name(name):
    if name.startswith("MLP "):
        return f"m{name[4:]}"
    layer, head = name[1:].split(".")
    return f"a{layer}.h{head}"


def _rebuild(pruned_nodes):
    cfg = {"target_sparsity": len(PRUNED) / len(NAMES), "scope": "both"}
    if pruned_nodes is not None:
        cfg["pruned_nodes"] = pruned_nodes
    return _reconstruct_circuit_graph(CFG, {"node_scores": SCORES}, {"algorithm": "eap-ig"}, cfg, "cpu")


def test_the_circuits_pruned_nodes_are_the_ones_left_out():
    graph = _rebuild(PRUNED)
    assert _kept(graph) == {_graph_name(n) for n in NAMES if n not in PRUNED}
    # the real scores stay on the graph for the baselines that read them
    assert torch.nanmean(graph.nodes_scores[~torch.isinf(graph.nodes_scores)]) > 1


def test_without_a_list_or_with_unknown_names_it_selects_by_sparsity():
    by_count = _kept(_rebuild(None))
    assert by_count == {_graph_name(n) for n in NAMES[len(PRUNED):]}
    assert _kept(_rebuild(["A0.1.Q"])) == by_count
