#!/usr/bin/env bash
# Run the Quasar training notebook headless on a Linux GPU VM (GCP L4). Run from the repo root.
# Full guide: training/gcp/README.md
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: training/gcp/run_train.sh --model {0.8b,2b} --mode {smoke,probe,full} [--push] [--shutdown]

Runs notebooks/train_quasar.ipynb headless (jupyter nbconvert, no timeout) and saves the executed notebook and a
log to runs/<date>-<model>-<mode>/.

  --model 0.8b|2b      base model: Qwen3.5-0.8B (Quasar-Mini) or Qwen3.5-2B (Quasar)
  --mode  smoke        54 smoke conversations, 10 steps (tests the whole pipeline)
          probe        memory probe: 3 steps at 3072 tokens; prints headroom, the max_seq_len verdict and
                       projected hours (use --model 2b)
          full         real training on sft_v1 (AryanKulkarni1104/quasar-sft, v1/)
  --push               push checkpoints and exports to the private HF model repo
                       (AryanKulkarni1104/quasar-2b or quasar-mini-0.8b); without it nothing is uploaded
  --shutdown           !!! POWERS OFF THIS VM WHEN THE RUN ENDS, WHETHER IT SUCCEEDED OR FAILED !!!
                       Runs `sudo shutdown -h now` so the VM stops billing GPU time. With --push, the log and
                       executed notebook are uploaded to the model repo first (runs/<run name>/). Anything only
                       on the VM's disk stays on the (stopped) disk; start the VM again to reach it.

Needs: HF_TOKEN in the environment (read -s HF_TOKEN && export HF_TOKEN). The token is never written to disk.
Environment: a venv at .venv-train (created with --system-site-packages so it reuses the image's torch);
the image's torch/torchvision/torchaudio are passed to pip as constraints and must not change.
EOF
}

MODEL="" MODE="" PUSH=false SHUTDOWN=false
while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="${2:-}"; shift 2 ;;
    --mode) MODE="${2:-}"; shift 2 ;;
    --push) PUSH=true; shift ;;
    --shutdown) SHUTDOWN=true; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done
[[ "$MODEL" == "0.8b" || "$MODEL" == "2b" ]] || { echo "ERROR: --model must be 0.8b or 2b" >&2; usage >&2; exit 2; }
[[ "$MODE" == "smoke" || "$MODE" == "probe" || "$MODE" == "full" ]] || { echo "ERROR: --mode must be smoke, probe or full" >&2; usage >&2; exit 2; }
if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "ERROR: HF_TOKEN is not set. Run:  read -s HF_TOKEN && export HF_TOKEN   (paste the token, press Enter)" >&2
  exit 2
fi
command -v nvidia-smi >/dev/null || { echo "ERROR: nvidia-smi not found: no NVIDIA driver on this machine" >&2; exit 2; }
REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null)" || { echo "ERROR: run this from inside the repo" >&2; exit 2; }
cd "$REPO_ROOT"
[[ -f notebooks/train_quasar.ipynb && -f training/requirements-train.txt ]] || { echo "ERROR: notebook or requirements missing" >&2; exit 2; }

RUN_NAME="$(date +%Y%m%d-%H%M%S)-${MODEL}-${MODE}"
RUN_DIR="$REPO_ROOT/runs/$RUN_NAME"
mkdir -p "$RUN_DIR"
LOG="$RUN_DIR/run.log"
OUTPUT_REPO="AryanKulkarni1104/$([[ "$MODEL" == "2b" ]] && echo quasar-2b || echo quasar-mini-0.8b)"
PY="${PYTHON:-python3}"

finish() {
  # Runs on every exit after this point (success, failure, Ctrl-C).
  local STATUS=$?
  echo "== run finished with status $STATUS ($RUN_NAME)" | tee -a "$LOG"
  echo "== disk after:" | tee -a "$LOG"; df -h "$REPO_ROOT" | tee -a "$LOG"
  if [[ "$SHUTDOWN" == true ]]; then
    if [[ "$PUSH" == true ]]; then
      echo "== uploading log + executed notebook to $OUTPUT_REPO/runs/$RUN_NAME" | tee -a "$LOG"
      # Token comes from the environment only (huggingface_hub reads HF_TOKEN); nothing is written to disk.
      "$VENV_PY" - "$RUN_DIR" "$OUTPUT_REPO" "$RUN_NAME" <<'PYEOF' 2>&1 | tee -a "$LOG" || echo "== upload FAILED (shutting down anyway)" | tee -a "$LOG"
import sys
from huggingface_hub import HfApi
run_dir, repo, name = sys.argv[1:4]
api = HfApi()
api.create_repo(repo, private=True, exist_ok=True)
if not api.repo_info(repo).private:
    raise SystemExit(f"{repo} is public; not uploading")
api.upload_folder(repo_id=repo, folder_path=run_dir, path_in_repo=f"runs/{name}",
                  allow_patterns=["run.log", "executed.ipynb"], commit_message=f"run log: {name}")
print("uploaded")
PYEOF
    fi
    echo "== --shutdown given: powering off this VM now (sudo shutdown -h now)" | tee -a "$LOG"
    sync
    sudo shutdown -h now
  fi
}
VENV_PY="$PY"
trap finish EXIT

{
  echo "== run $RUN_NAME | model $MODEL | mode $MODE | push $PUSH | shutdown $SHUTDOWN"
  echo "== commit $(git rev-parse --short HEAD) $(git diff --quiet && echo clean || echo DIRTY)"
  echo "== disk before:"; df -h "$REPO_ROOT"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
} 2>&1 | tee "$LOG"

# 1) venv that reuses the image's torch
VENV="$REPO_ROOT/.venv-train"
if [[ ! -x "$VENV/bin/python" ]]; then
  echo "== creating $VENV (--system-site-packages)" | tee -a "$LOG"
  "$PY" -m venv --system-site-packages "$VENV" 2>&1 | tee -a "$LOG"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
VENV_PY="$VENV/bin/python"

# 2) the image's torch build becomes a hard pip constraint
PREINSTALLED_TORCH="$("$VENV_PY" - <<'PYEOF'
import json, importlib.metadata as md
found = {}
for pkg in ("torch", "torchvision", "torchaudio"):
    try:
        found[pkg] = md.version(pkg)
    except md.PackageNotFoundError:
        pass
print(json.dumps(found))
PYEOF
)"
echo "== image torch: $PREINSTALLED_TORCH" | tee -a "$LOG"
"$VENV_PY" -c "import json,sys; d=json.loads(sys.argv[1]); sys.exit(0 if 'torch' in d else 1)" "$PREINSTALLED_TORCH" \
  || { echo "ERROR: no torch in the image; use a Deep Learning VM image with PyTorch + CUDA" | tee -a "$LOG"; exit 3; }
CONSTRAINTS="$RUN_DIR/torch_constraints.txt"
"$VENV_PY" -c "import json,sys; print('\n'.join(f'{k}=={v}' for k,v in json.loads(sys.argv[1]).items()))" "$PREINSTALLED_TORCH" > "$CONSTRAINTS"

# 3) install pins + notebook runner, never touching torch
echo "== pip install (constraints: $(tr '\n' ' ' < "$CONSTRAINTS"))" | tee -a "$LOG"
"$VENV_PY" -m pip install -q --upgrade pip 2>&1 | tee -a "$LOG"
"$VENV_PY" -m pip install -q -c "$CONSTRAINTS" -r training/requirements-train.txt nbconvert ipykernel matplotlib 2>&1 | tee -a "$LOG"
CAUSAL_CONV1D="not attempted"
if timeout 1500 "$VENV_PY" -m pip install -q -c "$CONSTRAINTS" --no-build-isolation causal-conv1d >>"$LOG" 2>&1 \
   && CC_VER="$("$VENV_PY" -c 'import causal_conv1d; print(causal_conv1d.__version__)' 2>>"$LOG")"; then
  CAUSAL_CONV1D="installed $CC_VER"
else
  CAUSAL_CONV1D="install failed (see run.log); continuing without it"
fi
echo "== causal_conv1d: $CAUSAL_CONV1D" | tee -a "$LOG"

# 4) verify: CUDA available, torch unchanged
"$VENV_PY" - "$PREINSTALLED_TORCH" <<'PYEOF' 2>&1 | tee -a "$LOG"   # pipefail: a failed check exits here
import json, sys, torch
before = json.loads(sys.argv[1])["torch"]
print(f"torch {torch.__version__} | torch.version.cuda {torch.version.cuda} | cuda available {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    sys.exit("ERROR: CUDA is not available (check nvidia-smi / the GPU driver)")
print(f"GPU {torch.cuda.get_device_name(0)} | bf16 supported {torch.cuda.is_bf16_supported()}")
if torch.__version__ != before:
    sys.exit(f"ERROR: torch changed during install: {before} -> {torch.__version__}")
PYEOF

# 5) config for the notebook (QUASAR_CONFIG_JSON overrides the config cell)
case "$MODE" in
  smoke) CFG="{\"SMOKE_TEST\": true, \"MEMORY_PROBE\": false}" ;;
  probe) CFG="{\"SMOKE_TEST\": true, \"MEMORY_PROBE\": true, \"MAX_SEQ_LEN\": 3072}" ;;
  full)  CFG="{\"SMOKE_TEST\": false, \"MEMORY_PROBE\": false}" ;;
esac
PUSH_JSON=$([[ "$PUSH" == true && "$MODE" != "probe" ]] && echo true || echo false)
export QUASAR_CONFIG_JSON="$("$VENV_PY" -c "import json,sys; c=json.loads(sys.argv[1]); c.update(MODEL_SIZE=sys.argv[2], PUSH_TO_HUB=sys.argv[3]=='true', GIT_COMMIT=sys.argv[4]); print(json.dumps(c))" "$CFG" "$MODEL" "$PUSH_JSON" "$(git rev-parse --short HEAD)")"
export QUASAR_INSTALLED=1 QUASAR_PREINSTALLED_TORCH="$PREINSTALLED_TORCH" QUASAR_CAUSAL_CONV1D="$CAUSAL_CONV1D"
echo "== QUASAR_CONFIG_JSON=$QUASAR_CONFIG_JSON" | tee -a "$LOG"

# 6) run the notebook headless
echo "== running notebook (no timeout); executed copy -> $RUN_DIR/executed.ipynb" | tee -a "$LOG"
set +e
"$VENV_PY" -m jupyter nbconvert --to notebook --execute notebooks/train_quasar.ipynb \
  --output-dir "$RUN_DIR" --output executed.ipynb --ExecutePreprocessor.timeout=-1 2>&1 | tee -a "$LOG"
NB_STATUS=${PIPESTATUS[0]}
set -e
echo "== notebook exit status $NB_STATUS" | tee -a "$LOG"
exit "$NB_STATUS"
