"""Build training/train_2b.ipynb: train Quasar (Qwen3.5-2B) on sft_v1 on a Windows (or Linux) PC with an NVIDIA GPU.

    python training/build_train_2b_notebook.py

Inlines contracts/tools_v1.json and training/sft_checks.py so the notebook does not depend on import paths. Settings
are the 0.8B v1 run's (checked against its files on Hugging Face before training: CLAUDE.md rule 3).
"""
from __future__ import annotations

import json
from pathlib import Path

import nbformat as nbf

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "training" / "train_2b.ipynb"
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell


def cells() -> list:
    tools_json = json.dumps(json.loads((REPO / "contracts" / "tools_v1.json").read_text(encoding="utf-8")), indent=1)
    checks_src = (REPO / "training" / "sft_checks.py").read_text(encoding="utf-8")
    pins = [l.strip() for l in (REPO / "training" / "requirements-train.txt").read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.startswith("#")]
    return [
        md("""# Quasar (Qwen3.5-2B): fine-tuning on `sft_v1` (Windows / Linux, NVIDIA GPU)

Trains **Quasar** (`unsloth/Qwen3.5-2B`, 16-bit LoRA, bf16) on `sft_v1` with **exactly the settings of the Quasar-Mini
v1 run** (checked against its files on Hugging Face before training). Built by `training/build_train_2b_notebook.py`;
edit that, not this file.

**GPU:** NVIDIA with bf16 (RTX 30 / 40 / 50 series, compute capability ≥ 8.0). The notebook measures memory on the
longest training examples before the real run and stops with a clear message if they don't fit (≥ 12 GB recommended;
8 GB cards are tested, not assumed).

### Setup (once, PowerShell, from the repo root)
```powershell
uv venv training/.venv --python 3.12
# CUDA build of torch. Driver >= 580 (CUDA 13): cu130. Older drivers: use cu126 instead.
uv pip install --python training/.venv/Scripts/python.exe "torch==2.14.1" torchvision --index-url https://download.pytorch.org/whl/cu130
uv pip install --python training/.venv/Scripts/python.exe -r training/requirements-train.txt ipykernel nbconvert matplotlib
training/.venv/Scripts/python.exe -m ipykernel install --user --name quasar-train --display-name "Quasar train (CUDA)"
```
Open this notebook with the **Quasar train (CUDA)** kernel (VS Code or Jupyter). Set your Hugging Face token first:
`$env:HF_TOKEN = "<token with write access>"` in the terminal you start Jupyter from (or the notebook asks for it
without echoing it; it is never saved).

### Running
1. Run once with `SMOKE_TEST = True` (default): 54 smoke conversations, 10 steps, about 5-10 minutes.
2. Set `SMOKE_TEST = False`, confirm `MAX_SEQ_LEN` (`SEQ_LEN_CONFIRMED = True`), run again. Multi-hour runs are most
   robust **headless** (no browser to disconnect):
   `training/.venv/Scripts/python.exe -m jupyter nbconvert --to notebook --execute training/train_2b.ipynb --output-dir runs --output train_2b_executed.ipynb --ExecutePreprocessor.timeout=-1`
3. Interrupted? Run again: it resumes from the latest checkpoint (local, then Hugging Face).

Windows sleep is blocked while training runs. Close other GPU programs (llama-server, games, the demo app) first."""),
        md("## 1. Config"),
        code('''# ---- what to train
MODEL_ID = "unsloth/Qwen3.5-2B"
SFT_REPO, SFT_VERSION = "AryanKulkarni1104/quasar-sft", "v1"      # v1/train.jsonl, v1/val.jsonl
DATA_REPO = "AryanKulkarni1104/quasar-astro-data"                  # only eval_fingerprints.json is read
REFERENCE_RUN = "AryanKulkarni1104/quasar-mini-0.8b"                 # the 0.8B v1 run: settings must match
OUTPUT_REPO, RUN_VERSION = "AryanKulkarni1104/quasar-2b", "v1"     # created private; versions never overwritten

SMOKE_TEST = True          # True: 54 smoke conversations, 10 steps. Set False for the real run.
PUSH_TO_HUB = None         # None = automatic: push for the real run, not for the smoke test
RESUME = "auto"            # "auto" = latest checkpoint (local, then hub); None = fresh; or a checkpoint path
SEED = 42

# ---- shared settings: identical to the Quasar-Mini v1 run (verified against its files in section 4)
MAX_SEQ_LEN = 3072         # must equal the 0.8B v1 run's value (DECISIONS D34); not recorded in its checkpoints:
SEQ_LEN_CONFIRMED = False  # set True once confirmed. The real run refuses to start until then.
LORA = dict(r=16, lora_alpha=16, lora_dropout=0, bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
TRAIN = dict(learning_rate=2e-4, lr_scheduler_type="cosine", warmup_steps=0.03, num_train_epochs=2,
             per_device_train_batch_size=1, gradient_accumulation_steps=16, save_eval_every=200,
             early_stopping_patience=2, optim="adamw_8bit", weight_decay=0.0)
SMOKE = dict(n_train=45, max_steps=10, save_eval_every=5)
LOG_EVERY = 10             # logging only (not a training setting): fewer lines keep long runs responsive
MIN_FREE_DISK_GB = 25      # checkpoints + merged 16-bit copy + GGUF build need room

import json as _json, os as _os
_overrides = _json.loads(_os.environ.get("QUASAR_CONFIG_JSON", "{}"))   # for headless/automated runs only
globals().update(_overrides)
if PUSH_TO_HUB is None:
    PUSH_TO_HUB = not SMOKE_TEST
if _overrides:
    print("config overrides (QUASAR_CONFIG_JSON):", _overrides)
print(f"{MODEL_ID} -> {OUTPUT_REPO}/{RUN_VERSION} | smoke={SMOKE_TEST} push={PUSH_TO_HUB} max_seq_len={MAX_SEQ_LEN}")'''),
        md("## 2. Pre-flight checks\n\nEverything that would otherwise fail hours in (or kill the kernel) is checked "
           "here first: GPU and driver, bf16, free GPU memory, RAM, disk, Windows Triton, package versions, and eval "
           "isolation (DECISIONS D38)."),
        code(f'''import os, sys, platform, shutil, importlib.metadata as md
from pathlib import Path
# set before torch/transformers are imported: no tokenizer worker threads, no Windows symlink warnings
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
IS_WINDOWS = platform.system() == "Windows"
NB_DIR = Path.cwd()
REPO_ROOT = next((p for p in [NB_DIR, *NB_DIR.parents] if (p / "contracts").is_dir() and (p / "training").is_dir()), None)
PINS = {pins!r}   # training/requirements-train.txt at build time
problems, warnings_ = [], []

def need(ok, msg):
    if not ok:
        problems.append(msg)

v = sys.version_info
need((3, 10) <= (v.major, v.minor) < (3, 15), f"Python {{platform.python_version()}}: use 3.10-3.14 (3.12 tested)")
try:
    import torch
except ImportError:
    raise SystemExit("torch is not installed in this kernel: follow the setup cell at the top, then pick the "
                     "'Quasar train (CUDA)' kernel")
print(f"OS {{platform.platform()}} | Python {{platform.python_version()}} | torch {{torch.__version__}} (CUDA build "
      f"{{torch.version.cuda}})")
if torch.version.cuda is None:
    raise SystemExit("This torch is the CPU-only build. Reinstall the CUDA build (setup cell: --index-url .../cu130 "
                     "or cu126), restart the kernel, run again.")
if not torch.cuda.is_available():
    raise SystemExit("CUDA build of torch, but no usable GPU: update the NVIDIA driver (cu130 needs driver >= 580; "
                     "otherwise install the cu126 build), check nvidia-smi, restart the kernel.")
GPU = torch.cuda.get_device_name(0)
cap = torch.cuda.get_device_capability(0)
free_b, total_b = torch.cuda.mem_get_info(0)
FREE_GB, TOTAL_GB = free_b / 1e9, total_b / 1e9
print(f"GPU {{GPU}} | compute capability {{cap[0]}}.{{cap[1]}} | VRAM {{TOTAL_GB:.1f}} GB total, {{FREE_GB:.1f}} GB free")
need(cap >= (8, 0) and torch.cuda.is_bf16_supported(),
     f"{{GPU}} has no bf16 (compute capability {{cap[0]}}.{{cap[1]}}). Both Quasar models train in bf16 (CLAUDE.md rule 3); "
     "use an RTX 30/40/50 series card or the GCP L4.")
big = "2B" in MODEL_ID
min_total = (8 if big else 4) if not SMOKE_TEST else (6 if big else 4)
need(TOTAL_GB >= min_total - 0.3, f"{{TOTAL_GB:.1f}} GB VRAM is too little for {{MODEL_ID}} (needs >= {{min_total}} GB "
     "before the memory check even starts); use a bigger GPU or the GCP L4. Never lower the settings (rule 8).")
if TOTAL_GB - FREE_GB > 1.0:
    warnings_.append(f"{{TOTAL_GB - FREE_GB:.1f}} GB of GPU memory is already in use by other programs (llama-server, "
                     "the demo app, a browser, a game?). Close them for a real run.")
try:
    import psutil
    ram = psutil.virtual_memory()
    print(f"RAM {{ram.total / 1e9:.1f}} GB total, {{ram.available / 1e9:.1f}} GB available")
    need(ram.total / 1e9 >= 12, "less than 12 GB of system RAM: loading the 2B can run out (and kill the kernel)")
except ImportError:
    warnings_.append("psutil not installed: RAM not checked")
disk_free = shutil.disk_usage(NB_DIR).free / 1e9
print(f"disk free here: {{disk_free:.0f}} GB")
need(disk_free >= (5 if SMOKE_TEST else MIN_FREE_DISK_GB), f"only {{disk_free:.0f}} GB free disk in {{NB_DIR}}")
if IS_WINDOWS:
    try:
        import triton  # Unsloth's kernels need triton-windows on Windows (installed with unsloth)
        print("triton", md.version("triton-windows") if any(d.metadata["Name"] == "triton-windows"
                                                            for d in md.distributions()) else triton.__version__)
    except ImportError:
        problems.append("triton is missing: uv pip install triton-windows (it normally comes with unsloth)")
for pin in PINS:
    name, want = pin.split("==")
    try:
        have = md.version(name)
    except md.PackageNotFoundError:
        problems.append(f"{{name}} not installed (pip install -r training/requirements-train.txt)")
        continue
    if have != want:
        warnings_.append(f"{{name}} {{have}} installed, {{want}} pinned (both models should use the same versions)")
# eval isolation (DECISIONS D38): no eval data outside the HF cache on a machine that trains
eval_dirs = [d for d in ([REPO_ROOT / "astro-data" / "data" / "eval_locked"] if REPO_ROOT else []) if d.exists()]
if eval_dirs:
    msg = (f"eval data outside the HF cache on this machine: {{eval_dirs[0]}}. Training must not run here (D38): move "
           "or delete that folder, or train on another machine.")
    (warnings_ if SMOKE_TEST else problems).append(msg + (" (smoke test only: allowed)" if SMOKE_TEST else ""))
if not SMOKE_TEST and not SEQ_LEN_CONFIRMED:
    problems.append(f"MAX_SEQ_LEN = {{MAX_SEQ_LEN}} is not confirmed to equal the Quasar-Mini v1 run's value; confirm it "
                    "and set SEQ_LEN_CONFIRMED = True (CLAUDE.md rule 3)")
for w in warnings_:
    print("WARNING:", w)
if problems:
    raise SystemExit("Pre-flight failed:\\n- " + "\\n- ".join(problems))
print("pre-flight OK")'''),
        md("## 3. Libraries and Hugging Face login\n\nThe token comes from `HF_TOKEN` in the environment, or is typed "
           "in without being echoed. It is never printed or written to disk."),
        code('''import unsloth  # noqa: F401  (must come before transformers/trl)
import gc, getpass, json, math, re, time
import transformers, trl
from unsloth import FastLanguageModel, is_bf16_supported
from huggingface_hub import HfApi, hf_hub_download, login
VERSIONS = {p: md.version(p) for p in ("unsloth", "unsloth_zoo", "torch", "transformers", "trl", "peft", "accelerate",
                                       "datasets", "bitsandbytes")}
for k, v_ in VERSIONS.items():
    print(f"{k:13s} {v_}")
HF_TOKEN = os.environ.get("HF_TOKEN") or getpass.getpass("Hugging Face token (write access, not echoed): ")
if not HF_TOKEN:
    raise SystemExit("no Hugging Face token")
login(token=HF_TOKEN, add_to_git_credential=False)
api = HfApi(token=HF_TOKEN)
print("authenticated as", api.whoami()["name"])'''),
        md("## 4. Same settings as Quasar-Mini v1 (checked, not assumed)\n\nReads the 0.8B run's `adapter_config.json` "
           "and final `trainer_state.json` from Hugging Face and stops if any shared setting differs (CLAUDE.md rule 3)."),
        code('''ref_files = api.list_repo_files(REFERENCE_RUN)
states = sorted((f for f in ref_files if re.fullmatch(r"v1/checkpoints/checkpoint-\\d+/trainer_state.json", f)),
                key=lambda f: int(re.search(r"checkpoint-(\\d+)", f).group(1)))
if not states:
    raise SystemExit(f"{REFERENCE_RUN} has no v1 trainer_state.json to compare against")
ref_ad = json.load(open(hf_hub_download(REFERENCE_RUN, "v1/adapter/adapter_config.json", token=HF_TOKEN)))
ref_ts = json.load(open(hf_hub_download(REFERENCE_RUN, states[-1], token=HF_TOKEN)))
lrs = [h["learning_rate"] for h in ref_ts["log_history"] if "learning_rate" in h]
warm = next(i for i, lr in enumerate(lrs) if lr >= max(lrs) * 0.999)   # steps until peak lr
ref = {"r": ref_ad["r"], "lora_alpha": ref_ad["lora_alpha"], "lora_dropout": ref_ad["lora_dropout"],
       "bias": ref_ad["bias"], "epochs": ref_ts["num_train_epochs"], "batch": ref_ts["train_batch_size"],
       "peak_lr": round(max(lrs), 8), "save_eval_every": ref_ts["save_steps"],
       "warmup_frac": round(warm / ref_ts["max_steps"], 3)}
ours = {"r": LORA["r"], "lora_alpha": LORA["lora_alpha"], "lora_dropout": LORA["lora_dropout"], "bias": LORA["bias"],
        "epochs": TRAIN["num_train_epochs"], "batch": TRAIN["per_device_train_batch_size"],
        "peak_lr": TRAIN["learning_rate"], "save_eval_every": TRAIN["save_eval_every"],
        "warmup_frac": TRAIN["warmup_steps"]}
targets_ok = all(t in ref_ad["target_modules"] for t in LORA["target_modules"])
bad = {k: (ours[k], ref[k]) for k in ours
       if not (abs(ours[k] - ref[k]) <= 0.006 if k == "warmup_frac" else ours[k] == ref[k])}
print("0.8B v1:", ref, "| grad-accum (from steps):", ref_ts["max_steps"], "steps")
print("2B now :", ours, "| grad-accum", TRAIN["gradient_accumulation_steps"])
if bad or not targets_ok:
    raise SystemExit(f"settings differ from the 0.8B v1 run (ours, theirs): {bad} targets_ok={targets_ok}")
print("shared settings match the Quasar-Mini v1 run")'''),
        md("## 5. Contracts (inlined `tools_v1` and SFT checks)"),
        code(checks_src.replace('"""Contract checks', '"""Inlined from training/sft_checks.py. Contract checks', 1)),
        code(f'''TOOLS_V1 = json.loads(r"""{tools_json}""")
assert tools_checksum(TOOLS_V1) == TOOLS_V1_SHA256, "inlined tools_v1 does not match CONTRACTS.md"
print("tools_v1 OK:", [t["function"]["name"] for t in TOOLS_V1])'''),
        md("## 6. Data: `sft_v1` (or the smoke set), contract-checked and decontaminated"),
        code('''import random

def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

if SMOKE_TEST:
    rows = read_jsonl(hf_hub_download(SFT_REPO, "smoke/sft_smoke.jsonl", repo_type="dataset", token=HF_TOKEN))
    random.Random(SEED).shuffle(rows)
    train_rows, val_rows = rows[:SMOKE["n_train"]], rows[SMOKE["n_train"]:]
else:
    train_rows = read_jsonl(hf_hub_download(SFT_REPO, f"{SFT_VERSION}/train.jsonl", repo_type="dataset", token=HF_TOKEN))
    val_rows = read_jsonl(hf_hub_download(SFT_REPO, f"{SFT_VERSION}/val.jsonl", repo_type="dataset", token=HF_TOKEN))
    report = json.load(open(hf_hub_download(SFT_REPO, f"{SFT_VERSION}/report.json", repo_type="dataset", token=HF_TOKEN)))
    if (len(train_rows), len(val_rows)) != (report["train"], report["val"]):
        raise SystemExit(f"sft_{SFT_VERSION} rows {len(train_rows)}/{len(val_rows)} != report {report['train']}/{report['val']}")
problems = {r.get("id"): validate_record(r, smoke=SMOKE_TEST) for r in train_rows + val_rows}
problems = {k: v_ for k, v_ in problems.items() if v_}
if problems:
    raise SystemExit(f"{len(problems)} records break CONTRACTS.md, e.g. {list(problems.items())[:3]}")
decon = Decontaminator(hf_hub_download(DATA_REPO, "v1/eval_fingerprints.json", repo_type="dataset", token=HF_TOKEN))
hit = [r["id"] for r in train_rows + val_rows if decon.record_hits(r)]
if hit:
    raise SystemExit(f"{len(hit)} records overlap the eval sets: {hit[:5]}")
from collections import Counter
print(f"train {len(train_rows)} | val {len(val_rows)} | contract OK | decontamination OK | "
      f"{dict(Counter(r['type'] for r in train_rows))}")'''),
        md("## 7. Model: 16-bit LoRA on the language layers (vision tower frozen)"),
        code('''if "model" in globals():   # re-running this cell: free the previous copy first (otherwise VRAM doubles)
    del model
    gc.collect(); torch.cuda.empty_cache()
seq_len = MAX_SEQ_LEN
model, processor = FastLanguageModel.from_pretrained(model_name=MODEL_ID, max_seq_length=seq_len, load_in_4bit=False,
                                                     load_in_16bit=True, full_finetuning=False, token=HF_TOKEN)
tokenizer = getattr(processor, "tokenizer", processor)
model = FastLanguageModel.get_peft_model(model, **LORA, use_gradient_checkpointing="unsloth", random_state=SEED)
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
vision_trainable = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and ("visual" in n or "vision" in n))
print(f"{type(model).__name__} | trainable {trainable:,} | vision trainable {vision_trainable} | "
      f"GPU memory {torch.cuda.memory_allocated() / 1e9:.2f} GB")
assert vision_trainable == 0, "vision layers must stay frozen"'''),
        md("## 8. Render with Qwen3.5's chat template (`tools=TOOLS_V1`); over-length examples dropped, never truncated"),
        code('''from datasets import Dataset

def to_dataset(rows, name):
    keep, dropped = [], []
    for r in rows:
        text = tokenizer.apply_chat_template(r["messages"], tools=TOOLS_V1, tokenize=False)
        n = len(tokenizer(text, add_special_tokens=False)["input_ids"])
        has_call = any(m.get("tool_calls") for m in r["messages"])
        (keep if n <= seq_len else dropped).append({"id": r["id"], "type": r["type"], "text": text, "n_tokens": n,
                                                    "has_tool_call": has_call})
    print(f"{name}: kept {len(keep)}, dropped {len(dropped)} over {seq_len} tokens")
    return Dataset.from_list(keep)

train_ds, val_ds = to_dataset(train_rows, "train"), to_dataset(val_rows, "val")
lens = sorted(train_ds["n_tokens"])
print(f"tokens per example: min {lens[0]}, p50 {lens[len(lens) // 2]}, p95 {lens[int(len(lens) * .95)]}, max {lens[-1]}")'''),
        md("## 9. Trainer (loss on assistant tokens only; single-process data prep, safe on Windows)"),
        code('''from transformers import EarlyStoppingCallback, TrainerCallback
from trl import SFTConfig, SFTTrainer
from unsloth.chat_templates import train_on_responses_only

OUT_DIR = str(NB_DIR / "outputs" / (f"{OUTPUT_REPO.split('/')[-1]}-{RUN_VERSION}" + ("-smoke" if SMOKE_TEST else "")))
every = SMOKE["save_eval_every"] if SMOKE_TEST else TRAIN["save_eval_every"]
hub_prefix = f"{RUN_VERSION}/checkpoints" + ("-smoke" if SMOKE_TEST else "")

class HubCheckpointPush(TrainerCallback):
    def on_save(self, args, state, control, **kw):
        if PUSH_TO_HUB:
            src = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
            api.upload_folder(repo_id=OUTPUT_REPO, folder_path=src,
                              path_in_repo=f"{hub_prefix}/checkpoint-{state.global_step}",
                              commit_message=f"checkpoint {state.global_step}")
            print(f"pushed checkpoint-{state.global_step}")

class NanGuard(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kw):
        for key in ("loss", "grad_norm", "eval_loss"):
            v_ = (logs or {}).get(key)
            if v_ is not None and not math.isfinite(v_):
                raise RuntimeError(f"{key} = {v_} at step {state.global_step}: training diverged; stopping")

if PUSH_TO_HUB:
    api.create_repo(OUTPUT_REPO, private=True, exist_ok=True)
    if not api.repo_info(OUTPUT_REPO).private:
        raise SystemExit(f"{OUTPUT_REPO} is public; refusing to push (make it private first)")

def make_config(**over):
    base = dict(output_dir=OUT_DIR, dataset_text_field="text", max_length=seq_len, packing=False, seed=SEED,
                per_device_train_batch_size=TRAIN["per_device_train_batch_size"],
                gradient_accumulation_steps=TRAIN["gradient_accumulation_steps"],
                learning_rate=TRAIN["learning_rate"], lr_scheduler_type=TRAIN["lr_scheduler_type"],
                warmup_steps=TRAIN["warmup_steps"], optim=TRAIN["optim"], weight_decay=TRAIN["weight_decay"],
                num_train_epochs=TRAIN["num_train_epochs"], bf16=is_bf16_supported(), fp16=not is_bf16_supported(),
                logging_steps=LOG_EVERY, report_to="none", per_device_eval_batch_size=1,
                dataset_num_proc=1, dataloader_num_workers=0)   # no worker processes: the usual Windows crash source
    base.update(over)
    return SFTConfig(**base)

args = make_config(max_steps=SMOKE["max_steps"] if SMOKE_TEST else -1, eval_strategy="steps", eval_steps=every,
                   save_strategy="steps", save_steps=every, save_total_limit=3, load_best_model_at_end=True,
                   metric_for_best_model="eval_loss", greater_is_better=False)
trainer = SFTTrainer(model=model, processing_class=tokenizer, train_dataset=train_ds, eval_dataset=val_ds, args=args,
                     callbacks=[EarlyStoppingCallback(early_stopping_patience=TRAIN["early_stopping_patience"]),
                                HubCheckpointPush(), NanGuard()])
trainer = train_on_responses_only(trainer, instruction_part="<|im_start|>user\\n",
                                  response_part="<|im_start|>assistant\\n", num_proc=1)
row = next(i for i, f in enumerate(train_ds["has_tool_call"]) if f)
labels = trainer.train_dataset[row]["labels"]
ids = trainer.train_dataset[row]["input_ids"]
trained = tokenizer.decode([t for t, l in zip(ids, labels) if l != -100])
assert "<tool_call>" in trained and "<tool_response>" not in trained and "# Tools" not in trained
print(f"label mask OK: {sum(l != -100 for l in labels)} of {len(labels)} tokens trained (assistant only)")'''),
        md("## 10. Memory check on the longest examples (before hours of training)\n\nOne real optimizer step "
           "(16 micro-batches, same settings) on the 16 longest training examples. If it does not fit, the notebook "
           "stops here with a clear message instead of crashing later. The LoRA weights are restored afterwards."),
        code('''longest = sorted(range(len(trainer.train_dataset)), key=lambda i: -len(trainer.train_dataset[i]["input_ids"]))[:16]
probe_ds = trainer.train_dataset.select(longest)
snapshot = {k: v_.detach().clone() for k, v_ in model.state_dict().items() if "lora_" in k}
torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
probe = SFTTrainer(model=model, processing_class=tokenizer, train_dataset=probe_ds,
                   args=make_config(output_dir=OUT_DIR + "-memcheck", max_steps=1, save_strategy="no",
                                    eval_strategy="no", logging_steps=1))
probe.train_dataset = probe_ds   # already tokenized and masked by the main trainer
t0 = time.time()
try:
    probe.train()
except torch.OutOfMemoryError as e:
    del probe; gc.collect(); torch.cuda.empty_cache()
    raise SystemExit(f"Out of GPU memory on the longest examples ({len(probe_ds[0]['input_ids'])} tokens) with "
                     f"{TOTAL_GB:.1f} GB VRAM: this GPU can't train {MODEL_ID} at max_seq_len {seq_len}. Use a bigger "
                     "GPU or the GCP L4; never lower the shared settings (CLAUDE.md rule 8).") from e
PEAK_RESERVED = torch.cuda.max_memory_reserved() / 1e9
SEC_PER_STEP = time.time() - t0
model.load_state_dict(snapshot, strict=False)   # undo the check's update
del probe, snapshot; gc.collect(); torch.cuda.empty_cache()
steps_total = math.ceil(len(train_ds) / TRAIN["gradient_accumulation_steps"]) * TRAIN["num_train_epochs"]
print(f"memory check OK: longest {len(probe_ds[0]['input_ids'])} tokens, peak {PEAK_RESERVED:.2f} GB reserved of "
      f"{TOTAL_GB:.1f} GB (headroom {TOTAL_GB - PEAK_RESERVED:.2f} GB); one step on the longest examples "
      f"{SEC_PER_STEP:.0f} s incl. compile")
if not SMOKE_TEST:
    print(f"full run: {steps_total} steps; upper-bound estimate {steps_total * SEC_PER_STEP / 3600:.1f} h "
          "(real examples are shorter than the longest ones)")'''),
        md("## 11. Train (resumes automatically; Windows stays awake; Ctrl-C / Stop saves a checkpoint)"),
        code('''import ctypes
from transformers.trainer_utils import get_last_checkpoint

def keep_awake(on: bool):
    if IS_WINDOWS:   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED while training; ES_CONTINUOUS alone clears it
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | (0x00000001 if on else 0))

def find_resume():
    if RESUME in (None, False):
        return None
    if RESUME != "auto":
        return RESUME
    local = get_last_checkpoint(OUT_DIR) if os.path.isdir(OUT_DIR) else None
    if local:
        return local
    if PUSH_TO_HUB and api.repo_exists(OUTPUT_REPO):
        steps = [int(m.group(1)) for f in api.list_repo_files(OUTPUT_REPO)
                 if (m := re.match(rf"{re.escape(hub_prefix)}/checkpoint-(\\d+)/", f))]
        if steps:
            from huggingface_hub import snapshot_download
            sub = f"{hub_prefix}/checkpoint-{max(steps)}"
            return os.path.join(snapshot_download(OUTPUT_REPO, allow_patterns=[f"{sub}/*"], token=HF_TOKEN), sub)
    return None

resume = find_resume()
print("resume from:", resume or "nothing (fresh run)")
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
keep_awake(True)
try:
    trainer.train(resume_from_checkpoint=resume)
except KeyboardInterrupt:
    trainer.save_model(os.path.join(OUT_DIR, "interrupted"))
    raise SystemExit("Stopped by you. Run this notebook again to resume from the last checkpoint "
                     f"(an extra copy of the current adapter is in {OUT_DIR}/interrupted).")
finally:
    keep_awake(False)
RUNTIME_S = time.time() - t0
PEAK_GB = torch.cuda.max_memory_reserved() / 1e9
print(f"done: global step {trainer.state.global_step} in {RUNTIME_S / 60:.1f} min, peak {PEAK_GB:.2f} GB reserved")'''),
        code('''import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
hist = trainer.state.log_history
tr = [(h["step"], h["loss"]) for h in hist if "loss" in h]
ev = [(h["step"], h["eval_loss"]) for h in hist if "eval_loss" in h]
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot(*zip(*tr), color="#257de0", lw=2, label="train loss")
if ev:
    ax.plot(*zip(*ev), color="#f47230", lw=2, marker="o", ms=5, label="val loss")
ax.set_xlabel("optimizer step"); ax.set_ylabel("loss"); ax.grid(color="#e6e6e6"); ax.legend(frameon=False)
ax.set_title(f"Quasar 2B {RUN_VERSION}{' (smoke)' if SMOKE_TEST else ''}")
for s_ in ("top", "right"):
    ax.spines[s_].set_visible(False)
fig.savefig(os.path.join(OUT_DIR, "loss_curve.png"), dpi=120, bbox_inches="tight")
plt.close(fig)
FINAL_TRAIN = tr[-1][1] if tr else None
FINAL_VAL = ev[-1][1] if ev else None
print(f"final train loss {FINAL_TRAIN} | final val loss {FINAL_VAL} -> {OUT_DIR}/loss_curve.png")
from IPython.display import Image, display
display(Image(os.path.join(OUT_DIR, "loss_curve.png")))'''),
        md("## 12. Sanity chats (greedy; informational: a smoke run is too short to learn the behaviour)"),
        code('''import datetime as dt
FastLanguageModel.for_inference(model)
TOOL_RE = re.compile(r"<tool_call>\\s*<function=([\\w_]+)>")

def chat(user, passages=None, location=None, max_new_tokens=256):
    now = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    prompt = tokenizer.apply_chat_template([system_message(now, location, passages), {"role": "user", "content": user}],
                                           tools=TOOLS_V1, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

PUNE = ("Pune", 18.52, 73.86)
for name, q, passages, loc, expect in [
    ("greeting", "Hi! Who are you?", None, None, "friendly reply, no tool"),
    ("fact", "Why does Mars look red?", [("wikipedia", "Mars", "Mars is the fourth planet from the Sun. Its surface is "
     "covered in iron oxide dust, which gives it a reddish appearance.")], None, "answer citing [1]"),
    ("sky_now", "Which planets can I see tonight at 9 pm?", None, PUNE, "sky_now with tonight's date"),
    ("scope_calc", "130 mm aperture, 900 mm focal length, 10 mm eyepiece: what magnification?", None, None, "scope_calc"),
    ("not sure", "What was the exact surface temperature on Pluto on 1 January 1850?",
     [("wikipedia", "Pluto", "Pluto is a dwarf planet in the Kuiper belt.")], None, "says it is not sure"),
    ("no location", "What planets are visible right now?", None, None, "asks for the location"),
]:
    reply = chat(q, passages, loc)
    print(f"### {name} (expect: {expect}; tool calls: {TOOL_RE.findall(reply) or 'none'})\\n{reply[:600]}\\n")'''),
        md("## 13. Export: adapter, merged 16-bit, GGUF Q4_K_M + Q8_0 (uploaded piece by piece, then deleted locally)"),
        code('''import shutil
EXPORT = Path(OUT_DIR) / "export"
target = RUN_VERSION + ("-smoke" if SMOKE_TEST else "")
EXPORT_ERRORS, SIZES = {}, {}

def disk_free(label):
    print(f"[disk] {label}: {shutil.disk_usage(OUT_DIR).free / 1e9:.1f} GB free")

def record_and_push(d, name):
    for f in Path(d).rglob("*"):
        if f.is_file():
            SIZES[f"{name}/{f.relative_to(d)}"] = f.stat().st_size
    if PUSH_TO_HUB:
        api.upload_folder(repo_id=OUTPUT_REPO, folder_path=str(d), path_in_repo=f"{target}/{name}",
                          commit_message=f"{target}: {name}")
        shutil.rmtree(d)
        print(f"pushed {name}; local copy deleted")

if PUSH_TO_HUB and any(f.startswith(f"{target}/") and not f.startswith(f"{target}/checkpoints")
                       for f in api.list_repo_files(OUTPUT_REPO)):
    raise SystemExit(f"{OUTPUT_REPO}/{target} already has exports; versions are never overwritten")
disk_free("before export")
model.save_pretrained(str(EXPORT / "adapter")); tokenizer.save_pretrained(str(EXPORT / "adapter"))
record_and_push(EXPORT / "adapter", "adapter"); disk_free("after adapter")
model.save_pretrained_merged(str(EXPORT / "merged_16bit"), tokenizer, save_method="merged_16bit")
record_and_push(EXPORT / "merged_16bit", "merged_16bit"); disk_free("after merged 16-bit")
build = EXPORT / "gguf_build"
try:
    model.save_pretrained_gguf(str(build), tokenizer, quantization_method=["q4_k_m", "q8_0"])
except Exception as e:  # GGUF needs llama.cpp; record the exact error, keep the adapter/merged exports
    EXPORT_ERRORS["gguf"] = f"{type(e).__name__}: {e}"
    print("GGUF export FAILED:", EXPORT_ERRORS["gguf"])
gguf_dir = EXPORT / "gguf"
gguf_dir.mkdir(parents=True, exist_ok=True)
stem = f"quasar-2b-{target}"
for f in EXPORT.rglob("*.gguf"):
    if f.parent != gguf_dir:
        f.replace(gguf_dir / f"{stem}.{f.stem.rsplit('.', 1)[-1]}.gguf")
for d in (build, EXPORT / f"{build.name}_gguf"):
    if d.exists():
        shutil.rmtree(d)
record_and_push(gguf_dir, "gguf"); disk_free("after GGUF")
if PUSH_TO_HUB:
    api.upload_file(path_or_fileobj=os.path.join(OUT_DIR, "loss_curve.png"), path_in_repo=f"{target}/loss_curve.png",
                    repo_id=OUTPUT_REPO, commit_message=f"{target}: loss curve")
for f, size in sorted(SIZES.items()):
    if size > 1e6:
        print(f"{size / 1e6:10.1f} MB  {f}")
print("errors:", EXPORT_ERRORS or "none")'''),
        md("## 14. `runs.md` row"),
        code('''import subprocess
r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=str(NB_DIR))
commit = r.stdout.strip() if r.returncode == 0 else "unknown"
fmt = lambda x: f"{x:.4f}" if isinstance(x, float) else str(x)
print("| date | model | data | commit | steps | train loss | val loss | runtime | GPU | notes |")
print("|---|---|---|---|---|---|---|---|---|---|")
print(f"| {dt.date.today().isoformat()} | {MODEL_ID} | {'smoke' if SMOKE_TEST else 'sft_' + SFT_VERSION} | {commit} | "
      f"{trainer.state.global_step} | {fmt(FINAL_TRAIN)} | {fmt(FINAL_VAL)} | {RUNTIME_S / 60:.1f} min | {GPU} (bf16) | "
      f"{platform.system()}; seq {seq_len}; peak {PEAK_GB:.2f} GB; memory check {PEAK_RESERVED:.2f} GB on the longest "
      f"examples |")'''),
    ]


def main() -> None:
    nb = nbf.v4.new_notebook()
    nb.cells = cells()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, OUT)
    print(f"wrote {OUT} ({len(nb.cells)} cells)")


if __name__ == "__main__":
    main()
