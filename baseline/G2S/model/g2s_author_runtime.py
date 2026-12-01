"""Load pinned author implementations without importing unused TorchText pipelines.

Neural layers and search are executed from their original source files. Package
initializers alone are bypassed because OpenNMT 1.2 imports incompatible legacy
TorchText even when its text datasets/trainer are not used. No neural monkeypatch.
Run in a dedicated process (the upstream packages use generic `models`/`utils`).
"""

import importlib
import inspect
import sys
import textwrap
import types
from pathlib import Path
from types import SimpleNamespace

MODEL_DIR = Path(__file__).resolve().parent


def initialize():
    if "models.graph2seq_series_rel" in sys.modules:
        return sys.modules["models.graph2seq_series_rel"].Graph2SeqSeriesRel
    upstream = MODEL_DIR / "graph2smiles_upstream"
    onmt = MODEL_DIR / "opennmt_py_1_2_0/onmt"
    if not upstream.joinpath("models/graph2seq_series_rel.py").is_file() or not onmt.is_dir():
        raise FileNotFoundError("Initialize G2S dependencies with git submodule update --init")
    for name, path in (
        [("onmt", onmt)]
        + [("onmt." + x, onmt / x) for x in ["modules", "utils", "models", "decoders", "translate"]]
        + [("models", upstream / "models"), ("utils", upstream / "utils")]
    ):
        if name in sys.modules:
            raise RuntimeError("Conflicting imported package: " + name)
        mod = types.ModuleType(name)
        mod.__path__ = [str(path)]
        sys.modules[name] = mod
        if "." in name:
            parent, child = name.rsplit(".", 1)
            setattr(sys.modules[parent], child, mod)
    expose = {
        "onmt.modules": [
            ("gate", "context_gate_factory"),
            ("global_attention", "GlobalAttention"),
            ("multi_headed_attn", "MultiHeadedAttention"),
            ("average_attn", "AverageAttention"),
        ],
        "onmt.decoders": [("transformer", "TransformerDecoder")],
        "onmt.translate": [
            ("beam_search", "BeamSearch"),
            ("beam_search", "GNMTGlobalScorer"),
            ("greedy_search", "GreedySearch"),
        ],
    }
    for package, items in expose.items():
        for module, attribute in items:
            setattr(
                sys.modules[package],
                attribute,
                getattr(importlib.import_module(package + "." + module), attribute),
            )
    return importlib.import_module("models.graph2seq_series_rel").Graph2SeqSeriesRel


def make_model(vocab, node_dim, edge_dim, dropout=0.3):
    import torch

    cls = initialize()
    # Only input tensor widths change for the documented TMC features.
    module = sys.modules[cls.__module__]
    module.ATOM_FDIM = [node_dim]
    module.BOND_FDIM = edge_dim
    args = SimpleNamespace(
        enable_amp=False,
        mpn_type="dgat",
        embed_size=256,
        encoder_hidden_size=256,
        encoder_num_layers=4,
        encoder_attn_heads=8,
        encoder_positional_encoding="none",
        encoder_emb_scale="sqrt",
        attn_enc_num_layers=6,
        attn_enc_hidden_size=256,
        attn_enc_heads=8,
        attn_enc_filter_size=2048,
        rel_pos="emb_only",
        rel_pos_buckets=11,
        decoder_num_layers=6,
        decoder_hidden_size=256,
        decoder_attn_heads=8,
        decoder_filter_size=2048,
        dropout=dropout,
        attn_dropout=dropout,
        max_relative_positions=4,
        predict_batch_size=1,
    )
    model = cls(args, vocab)
    # Pinned G2S search reorders decoder caches only when a hypothesis finishes.
    # Beam parents can change at every step. This inference-only one-condition
    # correction matches OpenNMT's translator; neural code/loss are untouched.
    # Verified by comparing beam scores to teacher-rescored generated prefixes.
    source = textwrap.dedent(inspect.getsource(cls.predict_step))
    old = "if any_finished:\n            self.map_state("
    assert source.count(old) == 1, "Upstream search changed: re-audit compatibility patch"
    source = source.replace(old, "if any_finished or beam_size > 1:\n            self.map_state(")
    namespace = dict(vars(module))
    exec(compile(source, str(Path(__file__).resolve()) + "::beam_cache_reorder", "exec"), namespace)
    model.predict_step = types.MethodType(namespace["predict_step"], model)
    for p in model.parameters():
        if p.ndim > 1 and p.requires_grad:
            torch.nn.init.xavier_uniform_(p)
    return model
