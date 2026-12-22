"""Tests for private Hugging Face sync guardrails and lean AWS bundle packing."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from quasar import sync_hf
from quasar.export.to_gguf import _normalize_unsloth_gguf


def test_ensure_private_repo_blocks_public_repo():
    class _PublicApi:
        def create_repo(self, *a, **kw):
            pass

        def repo_info(self, *a, **kw):
            return SimpleNamespace(private=False)

    with pytest.raises(RuntimeError, match="PUBLIC"):
        sync_hf.ensure_private_repo(_PublicApi(), "someone/public-repo")


def test_ensure_private_repo_allows_private_repo():
    class _PrivateApi:
        def create_repo(self, *a, **kw):
            self.created_private = kw.get("private")

        def repo_info(self, *a, **kw):
            return SimpleNamespace(private=True)

    api = _PrivateApi()
    sync_hf.ensure_private_repo(api, "TearCake/quasar-artifacts")
    assert api.created_private is True


def test_data_aws_bundle_round_trip(tmp_path: Path):
    v1_src = tmp_path / "v1_src"
    (v1_src / "data").mkdir(parents=True)
    (v1_src / "data" / "corpus_clean.jsonl").write_text('{"id":"1","text":"mars"}\n', encoding="utf-8")
    (v1_src / "data" / "orbit.jsonl").write_text("unused raw orbit\n", encoding="utf-8")
    (v1_src / "data" / "bright_stars.csv").write_text("id,name\n1,Sirius\n", encoding="utf-8")
    (v1_src / "eval_fingerprints.json").write_text('{"hashes":[]}', encoding="utf-8")

    stage = tmp_path / "stage"
    sync_hf.prepare_data_aws_bundle(v1_src, stage)
    assert (stage / "data" / "corpus_clean.jsonl.gz").exists()
    assert not (stage / "data" / "orbit.jsonl").exists()

    v1_dst = tmp_path / "v1_dst"
    sync_hf.unpack_data_aws_bundle(stage, v1_dst)
    assert (v1_dst / "data" / "corpus_clean.jsonl").read_text(encoding="utf-8") == '{"id":"1","text":"mars"}\n'
    assert (v1_dst / "data" / "bright_stars.csv").read_text(encoding="utf-8") == "id,name\n1,Sirius\n"
    assert (v1_dst / "eval_fingerprints.json").read_text(encoding="utf-8") == '{"hashes":[]}'


def test_pull_kind_with_subpath_copies_without_nesting(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(sync_hf, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(sync_hf, "resolve_token", lambda: "hf_dummy")

    def _fake_snapshot_download(*, repo_id, repo_type, token, allow_patterns, local_dir):
        assert repo_id == "AryanKulkarni1104/quasar-sft"
        assert allow_patterns == ["v1/**"]
        sub = Path(local_dir) / "v1"
        sub.mkdir(parents=True, exist_ok=True)
        (sub / "train.jsonl").write_text('{"messages":[]}\n', encoding="utf-8")
        (sub / "val.jsonl").write_text('{"messages":[]}\n', encoding="utf-8")

    monkeypatch.setattr(sync_hf, "snapshot_download", _fake_snapshot_download)
    dst = tmp_path / "data" / "sft" / "sft_v1"
    out = sync_hf.pull_kind("sft", "AryanKulkarni1104/quasar-sft", local_dir=dst, subpath="v1")
    assert out == dst
    assert (dst / "train.jsonl").exists()
    assert (dst / "val.jsonl").exists()
    assert not (dst / "v1").exists()


def test_normalize_unsloth_gguf_handles_sibling_gguf_dir_and_skips_mmproj(tmp_path: Path):
    export_dir = tmp_path / "_tmp_Q8_0"
    gguf_dir = tmp_path / "_tmp_Q8_0_gguf"
    export_dir.mkdir()
    gguf_dir.mkdir()
    (gguf_dir / "Qwen3.5-2B.BF16-mmproj.gguf").write_bytes(b"mmproj")
    (gguf_dir / "Qwen3.5-2B.Q8_0.gguf").write_bytes(b"main-model")

    out = _normalize_unsloth_gguf(export_dir, tmp_path / "quasar-2b-Q8_0.gguf")
    assert out.read_bytes() == b"main-model"
    assert not export_dir.exists()
    assert not gguf_dir.exists()
