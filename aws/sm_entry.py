"""SageMaker Training Job container entrypoint (/opt/ml/code/aws/sm_entry.py).

Unpacks the S3 training channel (`v1_aws`), bootstraps `uv` + `cmake`, runs `aws/run_g5_pipeline.sh`,
and copies key outputs (RAG index, SFT dataset, LoRA adapter, and GGUFs) into /opt/ml/model/.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
CODE_DIR = _HERE if (_HERE / "quasar").exists() else _HERE.parent
TRAINING_DIR = Path(os.environ.get("SM_CHANNEL_TRAINING", "/opt/ml/input/data/training"))
MODEL_OUT_DIR = Path(os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))


def _run(cmd: list[str] | str, *, shell: bool = False, env: dict[str, str] | None = None) -> None:
    print(f"+ {cmd}", flush=True)
    subprocess.run(cmd, cwd=str(CODE_DIR), shell=shell, env=env, check=True)


def _assemble_hf_token(env: dict[str, str]) -> None:
    if not env.get("HF_TOKEN") and env.get("HF_TOKEN_P1"):
        parts = []
        i = 1
        while f"HF_TOKEN_P{i}" in env:
            parts.append(env.pop(f"HF_TOKEN_P{i}"))
            i += 1
        env["HF_TOKEN"] = "".join(parts)


def main() -> None:
    os.chdir(CODE_DIR)
    sys.path.insert(0, str(CODE_DIR))

    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    _assemble_hf_token(env)
    env.update({
        "PYTHONUNBUFFERED": "1",
        "UV_LINK_MODE": "copy",
        "HF_HOME": "/tmp/hf_cache",
        "UV_CACHE_DIR": "/tmp/uv_cache",
        "VLLM_CACHE_ROOT": "/tmp/vllm_cache",
        "TORCH_HOME": "/tmp/torch_cache",
        "TMPDIR": "/tmp",
    })
    for d in ("/tmp/hf_cache", "/tmp/uv_cache", "/tmp/vllm_cache", "/tmp/torch_cache"):
        Path(d).mkdir(parents=True, exist_ok=True)

    # 1. Unpack S3 input channel (v1_aws compressed bundle) into astro-data/data/v1/
    v1_dst = CODE_DIR / "astro-data" / "data" / "v1"
    if (TRAINING_DIR / "data" / "corpus_clean.jsonl.gz").exists():
        print(f"Unpacking S3 training channel {TRAINING_DIR} -> {v1_dst}", flush=True)
        from quasar.sync_hf import unpack_data_aws_bundle

        unpack_data_aws_bundle(TRAINING_DIR, v1_dst)

    # 2. Ensure cmake/build tools (needed if Unsloth compiles llama.cpp), curl, and `uv` are available.
    if shutil.which("cmake") is None or shutil.which("g++") is None or shutil.which("curl") is None:
        _run(
            "apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "
            "build-essential cmake libcurl4-openssl-dev git curl",
            shell=True,
            env=env,
        )
    if shutil.which("uv") is None:
        _run([sys.executable, "-m", "pip", "install", "--no-cache-dir", "uv"], env=env)

    # 3. Execute the main GPU pipeline (streams stdout/stderr straight to CloudWatch Logs).
    _run(["bash", "aws/run_g5_pipeline.sh"], env=env)

    # 4. Copy final artifacts into /opt/ml/model so SageMaker archives them to S3 as well.
    MODEL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    copies = [
        (CODE_DIR / "data" / "rag", MODEL_OUT_DIR / "rag"),
        (CODE_DIR / "data" / "sft" / "sft_v1", MODEL_OUT_DIR / "sft_v1"),
        (CODE_DIR / "data" / "models" / "quasar-2b-lora" / "final_adapter", MODEL_OUT_DIR / "final_adapter"),
    ]
    for src, dst in copies:
        if src.exists():
            shutil.copytree(src, dst, dirs_exist_ok=True)

    gguf_dst = MODEL_OUT_DIR / "gguf"
    gguf_dst.mkdir(parents=True, exist_ok=True)
    for g in (CODE_DIR / "data" / "models" / "gguf").glob("quasar-2b-*.gguf"):
        if "f16" not in g.name:
            shutil.copy2(g, gguf_dst / g.name)

    print(f"SageMaker job artifacts staged in {MODEL_OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
