"""Pin the committed Day 3 artifacts to the checkpoint and to the docs.

results/day3_attention.json is the input of the browser demo and
docs/attention-heads.md quotes results/day3_head_stats.json, so these tests fail if
either drifts from what the code produces.
"""

import json
import re
from pathlib import Path

import numpy as np
import pytest

from tiny_transformer import load_checkpoint
from tiny_transformer.attention import EXPORT_FORMAT, describe_head, expand_map

ROOT = Path(__file__).resolve().parents[1]
ATTN = ROOT / "results" / "day3_attention.json"
STATS = ROOT / "results" / "day3_head_stats.json"
DOC = ROOT / "docs" / "attention-heads.md"


@pytest.fixture(scope="module")
def export():
    return json.loads(ATTN.read_text())


@pytest.fixture(scope="module")
def stats():
    return json.loads(STATS.read_text())


def test_committed_maps_match_the_checkpoint(export):
    model, tok, _ = load_checkpoint(ROOT / "checkpoints" / "day2_shakespeare.npz")
    assert export["format"] == EXPORT_FORMAT and len(export["prompts"]) == 3
    assert ATTN.stat().st_size < 150_000
    scale = export["scale"]
    for p in export["prompts"]:
        _, attn = model.forward(tok.encode(p["text"])[None, :], return_attn=True)
        for l in range(export["n_layer"]):
            for h in range(export["n_head"]):
                stored = expand_map(p["maps"][l][h], scale)
                assert np.max(np.abs(stored - attn[l][0, h])) <= 0.5 / scale + 1e-6


def test_committed_stats_are_consistent(stats, export):
    assert stats["windows"] == 1742 and stats["query_rows"] == 1742 * 63
    heads = [s for layer in stats["heads"] for s in layer]
    assert len(heads) == 8
    for s in heads:
        assert 0 <= s["entropy_norm"] <= 1 and 0 <= s["max_weight"] <= 1
        assert s["self"] == pytest.approx(s["offsets"][0], abs=1e-5)
        assert s["prev"] == pytest.approx(s["offsets"][1], abs=1e-5)
        assert s["labels"] == describe_head(s)
    assert export["head_stats"] == stats["heads"]   # the demo file embeds the same numbers


def test_doc_table_quotes_the_measured_numbers(stats):
    doc = DOC.read_text()
    for layer in stats["heads"]:
        for s in layer:
            row = re.search(rf"^\| L{s['layer']}H{s['head']} \| ([0-9.]+) \| ([0-9.]+) \| ([0-9.]+) \|", doc, re.M)
            assert row, f"L{s['layer']}H{s['head']} missing from the doc table"
            ent, ent_norm, dist = (float(x) for x in row.groups())
            assert ent == pytest.approx(s["entropy"], abs=5e-4)
            assert ent_norm == pytest.approx(s["entropy_norm"], abs=5e-4)
            assert dist == pytest.approx(s["distance"], abs=5e-3)
            assert "; ".join(s["labels"]) in doc
