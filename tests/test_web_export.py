"""The browser demo's assets (web/) are reproducible from the checkpoint.

scripts/export_web.py writes the float16 weights blob, its manifest, a copy of the Day 3
attention file and the NumPy parity fixture that web/test/parity.test.ts checks the
TypeScript forward pass against. These tests regenerate them and compare.
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from tiny_transformer import load_checkpoint

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "checkpoints" / "day2_shakespeare.npz"
WEB = ROOT / "web"

spec = importlib.util.spec_from_file_location("export_web", ROOT / "scripts" / "export_web.py")
export_web = importlib.util.module_from_spec(spec)
spec.loader.exec_module(export_web)


def test_weights_blob_and_manifest_are_reproducible(tmp_path):
    manifest = export_web.export_weights(CKPT, tmp_path / "day2_shakespeare.bin", tmp_path / "m.json")
    committed = WEB / "public" / "model"
    assert (tmp_path / "day2_shakespeare.bin").read_bytes() == (committed / "day2_shakespeare.bin").read_bytes()
    assert manifest == json.loads((committed / "day2_shakespeare.json").read_text())
    assert manifest["num_params"] == 112_577 and manifest["format"] == export_web.WEB_FORMAT


def test_blob_decodes_to_the_checkpoint_weights():
    manifest = json.loads((WEB / "public" / "model" / "day2_shakespeare.json").read_text())
    blob = np.frombuffer((WEB / "public" / "model" / manifest["weights"]).read_bytes(), dtype="<f2")
    model, tok, _ = load_checkpoint(CKPT)
    state = model.state_dict()
    assert len(blob) == sum(t["size"] for t in manifest["tensors"]) == manifest["num_params"]
    assert manifest["vocab"] == "".join(tok.chars)
    for t in manifest["tensors"]:
        w = blob[t["offset"]: t["offset"] + t["size"]].reshape(t["shape"])
        np.testing.assert_array_equal(w.astype(np.float32), state[t["name"]])


def test_attention_copy_matches_results():
    assert (WEB / "public" / "day3_attention.json").read_bytes() == \
        (ROOT / "results" / "day3_attention.json").read_bytes()


def test_parity_fixture_matches_a_fresh_numpy_run():
    committed = json.loads((WEB / "test" / "fixtures" / "parity.json").read_text())
    m64, m32, tok, _ = export_web.float64_model(CKPT)
    fresh = export_web.build_fixture(m64, m32, tok)
    assert fresh["prompt"] == committed["prompt"] and fresh["ids"] == committed["ids"]
    assert fresh["greedy"] == committed["greedy"]
    np.testing.assert_allclose(fresh["logits"], committed["logits"], rtol=0, atol=1e-10)
    for lf, lc in zip(fresh["attn"], committed["attn"]):
        for hf, hc in zip(lf, lc):
            for rf, rc in zip(hf, hc):
                np.testing.assert_allclose(rf, rc, rtol=0, atol=1e-12)
    for sf, sc in zip(fresh["sampling"], committed["sampling"]):
        np.testing.assert_allclose(sf["probs"], sc["probs"], rtol=0, atol=1e-10)
    np.testing.assert_allclose(fresh["logits_float32_last"], committed["logits_float32_last"], atol=1e-4)


def test_float64_reference_agrees_with_the_float32_model():
    """The fixture uses a float64 copy of the float16 weights; the CLI uses float32."""
    fx = json.loads((WEB / "test" / "fixtures" / "parity.json").read_text())
    gap = np.max(np.abs(np.array(fx["logits"][-1]) - np.array(fx["logits_float32_last"])))
    assert gap < 1e-4
