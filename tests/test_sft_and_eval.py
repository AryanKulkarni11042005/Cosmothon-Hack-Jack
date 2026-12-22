"""Tests for SFT decontamination, quality filtering, SkyBench, and evaluation metrics."""
from __future__ import annotations

import json
from dataclasses import dataclass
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
from quasar.train.train_sft import build_sft_kwargs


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
    assert len(sb) == 30
    assert all(item["ground_truth"] and item["required_tokens"] for item in sb)
    assert len({item["id"] for item in sb}) == len(sb)


def test_eval_metrics_bold_think_units_and_negation():
    assert extract_choice_letters("**Answer:** B", set("ABCD")) == "B"
    assert extract_choice_letters("**A.** Orion Nebula", set("ABCD")) == "A"
    assert extract_choice_letters("reasoning text\n</think>\n\nC", set("ABCD")) == "C"

    ev_unit = ["The telescope has a 1200 mm focal length and 200 mm aperture."]
    unit_claims = verify_claims_against_evidence("The telescope has a 1.2 m focal length and 20 cm aperture.", ev_unit)
    assert unit_claims and unit_claims[0]["grounded"] is True

    ev_neg = ["Mars appears red because of iron oxide dust on its surface."]
    neg_claims = verify_claims_against_evidence("Mars is not red because of iron oxide dust on its surface.", ev_neg)
    assert neg_claims and neg_claims[0]["grounded"] is False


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


def test_build_sft_kwargs_adapts_legacy_and_modern_trl(tmp_path: Path):
    @dataclass
    class _ModernCfg:
        output_dir: str = ""
        max_length: int = 1024
        dataset_text_field: str = "text"
        packing: bool = False
        per_device_train_batch_size: int = 4
        per_device_eval_batch_size: int = 4
        gradient_accumulation_steps: int = 4
        learning_rate: float = 2e-4
        lr_scheduler_type: str = "cosine"
        warmup_steps: float = 0.0
        num_train_epochs: int = 2
        bf16: bool = True
        fp16: bool = False
        logging_steps: int = 10
        eval_strategy: str = "steps"
        eval_steps: int = 200
        save_strategy: str = "steps"
        save_steps: int = 200
        save_total_limit: int = 3
        load_best_model_at_end: bool = True
        metric_for_best_model: str = "eval_loss"
        report_to: str = "none"
        seed: int = 42

    class _ModernTrainer:
        def __init__(self, model=None, processing_class=None, train_dataset=None, eval_dataset=None, args=None):
            pass

    class _FakeProc:
        tokenizer = "inner_tok"

    cfg_kw, trn_kw = build_sft_kwargs(
        sft_config_cls=_ModernCfg,
        sft_trainer_cls=_ModernTrainer,
        output_dir=tmp_path,
        max_seq_length=2048,
        batch_size=4,
        grad_accum=4,
        epochs=2,
        lr=2e-4,
        save_steps=200,
        use_bf16=True,
        tokenizer=_FakeProc(),
    )
    assert cfg_kw["max_length"] == 2048
    assert "max_seq_length" not in cfg_kw
    assert cfg_kw["warmup_steps"] == 0.03
    assert "warmup_ratio" not in cfg_kw
    assert trn_kw == {"processing_class": "inner_tok"}

    @dataclass
    class _LegacyCfg:
        output_dir: str = ""
        max_seq_length: int = 1024
        per_device_train_batch_size: int = 4
        per_device_eval_batch_size: int = 4
        gradient_accumulation_steps: int = 4
        learning_rate: float = 2e-4
        lr_scheduler_type: str = "cosine"
        warmup_ratio: float = 0.03
        num_train_epochs: int = 2
        bf16: bool = False
        fp16: bool = True
        logging_steps: int = 10
        evaluation_strategy: str = "steps"
        eval_steps: int = 200
        save_strategy: str = "steps"
        save_steps: int = 200
        save_total_limit: int = 3
        load_best_model_at_end: bool = True
        metric_for_best_model: str = "eval_loss"
        report_to: str = "none"
        seed: int = 42

    class _LegacyTrainer:
        def __init__(self, model=None, tokenizer=None, dataset_text_field=None, packing=False, args=None):
            pass

    lcfg_kw, ltrn_kw = build_sft_kwargs(
        sft_config_cls=_LegacyCfg,
        sft_trainer_cls=_LegacyTrainer,
        output_dir=tmp_path,
        max_seq_length=2048,
        batch_size=4,
        grad_accum=4,
        epochs=2,
        lr=2e-4,
        save_steps=200,
        use_bf16=False,
        tokenizer="raw_tok",
    )
    assert lcfg_kw["max_seq_length"] == 2048
    assert lcfg_kw["warmup_ratio"] == 0.03
    assert lcfg_kw["evaluation_strategy"] == "steps"
    assert ltrn_kw == {"dataset_text_field": "text", "packing": False, "tokenizer": "raw_tok"}
