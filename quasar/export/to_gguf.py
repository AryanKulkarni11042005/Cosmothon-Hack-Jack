"""Merge LoRA adapter and convert to GGUF (Q4_K_M and Q8_0) via Unsloth or llama.cpp."""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from ..config import MODELS_DIR


def _normalize_unsloth_gguf(export_dir: Path, target_file: Path) -> Path:
    """Move the generated model .gguf out of Unsloth's export folder (`<dir>` or `<dir>_gguf`) to `target_file`."""
    if target_file.exists():
        return target_file
    if export_dir.is_file() and export_dir.suffix == ".gguf":
        shutil.move(str(export_dir), str(target_file))
        return target_file

    gguf_sibling = export_dir.with_name(f"{export_dir.name}_gguf")
    search_dirs = [d for d in (gguf_sibling, export_dir) if d.exists()]
    candidates = sorted(p for d in search_dirs for p in d.rglob("*.gguf"))
    model_candidates = [p for p in candidates if "mmproj" not in p.name.lower()]
    chosen = (model_candidates or candidates)[:1]
    if not chosen:
        raise FileNotFoundError(f"No .gguf file produced in {export_dir} or {gguf_sibling}")

    shutil.move(str(chosen[0]), str(target_file))
    for d in (export_dir, gguf_sibling):
        shutil.rmtree(d, ignore_errors=True)
    return target_file


def export_gguf(
    *,
    adapter_dir: Path,
    out_dir: Path = MODELS_DIR / "gguf",
    llama_cpp_dir: Path | None = None,
    quants: tuple[str, ...] = ("Q8_0", "Q4_K_M"),
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    merged_dir = out_dir / "merged_16bit"

    if llama_cpp_dir is None:
        from unsloth import FastLanguageModel

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(adapter_dir), max_seq_length=2048, load_in_4bit=False
        )
        written: list[Path] = []
        for q in quants:
            tmp_dir = out_dir / f"_tmp_{q}"
            model.save_pretrained_gguf(str(tmp_dir), tokenizer, quantization_method=q.lower())
            written.append(_normalize_unsloth_gguf(tmp_dir, out_dir / f"quasar-2b-{q}.gguf"))
        return written

    # Explicit llama.cpp conversion path (predictable CLI output filenames)
    from peft import AutoPeftModelForCausalLM
    from transformers import AutoTokenizer

    if not merged_dir.exists():
        tok = AutoTokenizer.from_pretrained(str(adapter_dir))
        peft_model = AutoPeftModelForCausalLM.from_pretrained(str(adapter_dir), device_map="auto")
        merged = peft_model.merge_and_unload()
        merged.save_pretrained(str(merged_dir))
        tok.save_pretrained(str(merged_dir))

    f16_gguf = out_dir / "quasar-2b-f16.gguf"
    subprocess.run(
        [sys.executable, str(llama_cpp_dir / "convert_hf_to_gguf.py"), str(merged_dir), "--outfile", str(f16_gguf), "--outtype", "f16"],
        check=True,
    )
    quant_bin = llama_cpp_dir / "build" / "bin" / "llama-quantize"
    outputs: list[Path] = []
    for q in quants:
        target = out_dir / f"quasar-2b-{q}.gguf"
        subprocess.run([str(quant_bin), str(f16_gguf), str(target), q], check=True)
        outputs.append(target)
    return outputs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=MODELS_DIR / "gguf")
    ap.add_argument("--llama-cpp-dir", type=Path, default=None)
    ap.add_argument("--quants", nargs="+", default=["Q8_0", "Q4_K_M"])
    args = ap.parse_args()
    res = export_gguf(adapter_dir=args.adapter_dir, out_dir=args.out_dir, llama_cpp_dir=args.llama_cpp_dir, quants=tuple(args.quants))
    print("Exported:", [str(p) for p in res])


if __name__ == "__main__":
    main()
