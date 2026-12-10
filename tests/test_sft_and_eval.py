"""Tests for SFT decontamination, quality filtering, SkyBench, and evaluation metrics."""
from __future__ import annotations

import json
from pathlib import Path

from quasar.eval.metrics import (
    extract_bool,
    extract_choice_letters,
    hallucination_rate,
    score_tool_call,
    verify_claims_against_evidence,
)
from quasar.eval.run_eval import SYSTEM_BASE, _extract_tool_calls
from quasar.eval.skybench import build_skybench
from quasar.sft.decontaminate import Decontaminator, _h, normalize
from quasar.sft.quality import build_sft_v1
from quasar.tools import format_xml_tool_call


def test_decontaminator_flags_13gram_and_short_phrase(tmp_path: Path):
    eval_text = "this is an exact thirteen word astronomy exam question used only for eval"
    words = normalize(eval_text).split()
    h13 = _h(" ".join(words[:13]))

    short_phrase = "eight word astronomy phrase hidden in corpus text"
    sw = normalize(short_phrase).split()
    pre = _h(" ".join(sw[:8]))
    full = _h(" ".join(sw))

    fp_path = tmp_path / "fp.json"
    fp_path.write_text(
        json.dumps({"hashes": [h13], "short_min_words": 8, "short_hashes": {"8": [[pre, full]]}}),
        encoding="utf-8",
    )

    dec = Decontaminator(fp_path)
    assert dec.is_contaminated_messages([{"role": "user", "content": eval_text}])
    assert dec.is_contaminated_messages([{"role": "assistant", "content": f"Answer: {short_phrase}"}])
    assert not dec.is_contaminated_messages([{"role": "user", "content": "Why does Mars appear red?"}])


def test_build_sft_v1_filters_dedupes_and_decontaminates(tmp_path: Path):
    fp_path = tmp_path / "fp.json"
    leaked = "this leaked eval question has thirteen words inside it that should trigger decontamination check"
    h13 = _h(" ".join(normalize(leaked).split()[:13]))
    fp_path.write_text(json.dumps({"hashes": [h13], "short_hashes": {}, "short_min_words": 8}), encoding="utf-8")

    good_msg = {
        "kind": "tool_call",
        "chunk_id": "tool:catalog",
        "messages": [
            {"role": "user", "content": "Tell me about M42."},
            {"role": "assistant", "content": format_xml_tool_call("catalog", {"name": "M42"})},
            {"role": "tool", "name": "catalog", "content": '{"found": true}'},
            {"role": "assistant", "content": "M42 is the Orion Nebula in Orion."},
        ],
    }
    bad_xml = {
        "kind": "tool_call",
        "messages": [
            {"role": "user", "content": "Broken call"},
            {"role": "assistant", "content": "<tool_call><function=nonexistent></function></tool_call>"},
        ],
    }
    contaminated = {
        "kind": "grounded_qa",
        "messages": [
            {"role": "user", "content": leaked},
            {"role": "assistant", "content": "Yes."},
        ],
    }
    raw_path = tmp_path / "raw.jsonl"
    raw_path.write_text(
        "\n".join(json.dumps(x) for x in [good_msg, good_msg, bad_xml, contaminated]) + "\n",
        encoding="utf-8",
    )

    gc_path = tmp_path / "gc.jsonl"
    gc_path.write_text(
        json.dumps({"id": "gc-1", "messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}]}) + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "sft_v1"
    rep = build_sft_v1(raw_path, out_dir, general_chat_path=gc_path, fingerprints_path=fp_path, max_general_chat=1, val_ratio=0.5)
    assert rep["dropped_dup"] == 1
    assert rep["dropped_invalid"] == 1
    assert rep["dropped_decontam"] == 1
    assert rep["total_kept"] == 2
    assert (out_dir / "train.jsonl").exists() and (out_dir / "val.jsonl").exists()


def test_eval_metrics_and_skybench():
    assert extract_choice_letters("Answer: B. Jupiter", {"A", "B", "C", "D"}) == "B"
    assert extract_choice_letters("The correct choices are A, C.", {"A", "B", "C", "D"}) == "AC"
    assert extract_bool("True. Venus has a thick CO2 atmosphere.") is True
    assert extract_bool("False, Mercury has no moons.") is False

    ev = ["Mars has a reddish color caused by iron oxide rust dust on its surface and a 24.6 hour day."]
    ans = "Mars looks red because of iron oxide dust on its surface. Its moon Phobos has a radius of 9999 km."
    claims = verify_claims_against_evidence(ans, ev)
    assert len(claims) == 2
    assert claims[0]["grounded"] is True
    assert claims[1]["grounded"] is False
    assert hallucination_rate(ans, ev) == 0.5

    no_num_claims = verify_claims_against_evidence("Here are some unrelated words without numbers.", ev)
    assert no_num_claims and no_num_claims[0]["grounded"] is False
    assert json.dumps(no_num_claims)

    xml = format_xml_tool_call("scope_calc", {"aperture_mm": 200, "focal_length_mm": 1200})
    name_ok, args_ok = score_tool_call(xml, "scope_calc", {"aperture_mm": 200, "focal_length_mm": 1200})
    assert name_ok and args_ok

    sb = build_skybench()
    assert len(sb) == 18
    assert all(item["ground_truth"] and item["required_tokens"] for item in sb)


def test_run_eval_extracts_openai_and_xml_tool_calls():
    assert "[1]" in SYSTEM_BASE
    oai = {
        "content": None,
        "tool_calls": [
            {"id": "call_9", "function": {"name": "catalog", "arguments": '{"name": "M42"}'}}
        ],
    }
    calls = _extract_tool_calls(oai)
    assert calls == [{"id": "call_9", "name": "catalog", "arguments": {"name": "M42"}}]

    xml_msg = {"content": format_xml_tool_call("catalog", {"name": "M31"})}
    assert _extract_tool_calls(xml_msg) == [{"name": "catalog", "arguments": {"name": "M31"}}]
