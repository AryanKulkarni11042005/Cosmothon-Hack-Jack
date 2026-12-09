# Training Quasar (2B) on the GCP L4 VM

The 2B model trains on a Google Cloud Compute Engine VM with **1× NVIDIA L4 (24 GB, bf16)**. The 0.8B trains on a
local RTX 3050 (bf16). Kaggle is only a fallback. Decisions: `DECISIONS.md` D36.

| | |
|---|---|
| VM name (`VM_NAME`) | `instance-20261209-182822` |
| Zone (`ZONE`) | `asia-southeast1-c` (region `asia-southeast1`; project quota there: 1 L4) |
| Machine | `g2-standard-4` (1× NVIDIA L4 24 GB) |
| Disk | 100 GB `pd-balanced` |
| Image | Deep Learning on Linux, PyTorch + CUDA 12 (created in the console) |
| Code branch | **`aryan-branch`** (all training code lives there) |

In the commands below, replace `VM_NAME`, `ZONE` and `PROJECT_ID`, e.g. `VM_NAME=instance-20261209-182822`.

## Money

> ⚠️ A GPU VM bills for every minute it runs.
>
> - **Set a budget alert** (Billing → Budgets & alerts) before using the VM.
> - The VM is **stopped when not in use**. Each session: **start it → run → it stops again.**
> - **In every session, start a safety timer right after you connect:** `sudo shutdown -h +240` powers the VM off
>   after 4 hours even if you forget it (`sudo shutdown -c` cancels it). For a full run that needs longer, set the
>   timer to the probe's projected hours + 1 h instead (e.g. `sudo shutdown -h +600`), or a 4-hour timer will kill
>   the run.
> - Long runs use `--shutdown`, which powers the VM off when the run ends.
> - A stopped VM still bills for its disk; delete the VM when the project is done.

## Quick start (every session)

```bash
# on your laptop
gcloud compute instances start VM_NAME --zone=ZONE
gcloud compute ssh VM_NAME --zone=ZONE

# on the VM
sudo shutdown -h +240                         # safety timer (longer for full runs, see Money)
tmux new -s train                             # or: tmux attach -t train
cd CosmothonV1 && git -c credential.helper= pull origin aryan-branch
read -s HF_TOKEN && export HF_TOKEN           # paste the Hugging Face token, press Enter
bash training/gcp/run_train.sh --model 2b --mode smoke     # or probe / full (see step 4)
```

The first session also needs step 0 and step 2 below.

## 0. Before the first session: push the branch (on your laptop)

The VM clones from GitHub, so `aryan-branch` must be there with your latest commits:

```bash
git checkout aryan-branch
git push -u origin aryan-branch               # later: just `git push` after each commit
```

## 1. Start the VM and connect

```bash
gcloud config set project PROJECT_ID
gcloud compute instances start VM_NAME --zone=ZONE
gcloud compute ssh VM_NAME --zone=ZONE
```

On the VM:

```bash
sudo shutdown -h +240           # safety timer (see Money)
nvidia-smi                      # must show the L4; see "Common errors" if it doesn't
tmux new -s train               # detach: Ctrl-b then d; reattach: tmux attach -t train
```

Everything below runs inside tmux, so a dropped SSH connection doesn't stop training.

## 2. Get the code (first session only)

Create a **fine-grained** GitHub token with access to this repo only and **Contents: Read-only**. Then clone
**`aryan-branch`**:

```bash
git -c credential.helper= clone -b aryan-branch https://github.com/AryanKulkarni11042005/CosmothonV1.git
cd CosmothonV1
git branch --show-current       # must print: aryan-branch
```

Username: your GitHub username; password: paste the token. `credential.helper=` stops git from storing it.
In later sessions: `cd CosmothonV1 && git -c credential.helper= pull origin aryan-branch`.

## 3. Give the run your Hugging Face token

```bash
read -s HF_TOKEN && export HF_TOKEN     # paste the token, press Enter; nothing is echoed or saved
```

Use a token with **write** access if you'll pass `--push`. Set it again in each new shell or tmux window.

## 4. Train: smoke, then probe, then full

Run these in order. Each one writes `runs/<date>-<model>-<mode>/run.log` and `executed.ipynb`.

| Step | Command | What it does | Then |
|---|---|---|---|
| 1. Smoke | `bash training/gcp/run_train.sh --model 2b --mode smoke` | 10 steps on the 54 smoke conversations: tests install, data checks, training, sanity chats and export | Check the log ends with `notebook exit status 0` |
| 2. Probe | `bash training/gcp/run_train.sh --model 2b --mode probe` | 3 steps at 3072 tokens: peak memory, the `max_seq_len` verdict and projected full-run hours | Send the `VERDICT:` line, the `PROBE_RESULT` block and the versions block to the team; `max_seq_len` for both models is decided from it (DECISIONS D34) |
| 3. Full | `bash training/gcp/run_train.sh --model 2b --mode full --push --shutdown` | The real run on `sft_v1`, checkpoints every 200 steps, exports at the end | Only after `sft_v1` exists and `max_seq_len` is decided; set the safety timer to the projected hours + 1 h first |

What the script does:

- **Install:** uses **uv** (installed with the official installer if missing; pip only if uv can't be installed, and
  the log says which one ran). It creates `.venv-train` from the image's Python with `--system-site-packages`, so the
  image's torch is reused, then installs `training/requirements-train.txt`. The image's torch/torchvision/torchaudio
  are passed as constraints to every install, `causal_conv1d` included (its failure is logged, not fatal).
- **Checks before training:** the run stops if torch changed, if a torch got installed inside `.venv-train`, if CUDA
  is unavailable, or if the GPU has no bf16.
- **`--shutdown` powers the VM off when the run ends, whether it succeeded or failed.** With `--push`, the log and
  executed notebook are uploaded to the model repo first.
- **`--push`** sends checkpoints (every 200 steps) and exports to the private repo `AryanKulkarni1104/quasar-2b`. If a
  run dies, start the VM again and rerun the same command: it resumes from the latest checkpoint.

## 5. Check the results

```bash
ls runs/                                    # one folder per run: run.log, executed.ipynb
tail -50 runs/<run-name>/run.log
```

Copy a run folder to your laptop (from your laptop):

```bash
gcloud compute scp --recurse VM_NAME:~/CosmothonV1/runs/<run-name> . --zone=ZONE
```

Pushed exports are at `https://huggingface.co/AryanKulkarni1104/quasar-2b/tree/main/v1`. Add the `runs.md` row
printed at the end of the notebook to `runs.md` (on `aryan-branch`, from your laptop).

## 6. Stop the VM

```bash
sudo shutdown -h now                                     # on the VM, or from your laptop:
gcloud compute instances stop VM_NAME --zone=ZONE        # stops GPU billing; the disk is still billed
```

## Recreating the VM (only if it's lost)

The VM was created in the console. To make an equivalent one from the command line, first check the quota and pick a
Deep Learning image family with PyTorch + CUDA 12 (names change, so list them):

```bash
gcloud compute project-info describe --flatten=quotas \
  --format="table(quotas.metric,quotas.limit,quotas.usage)" | grep GPUS_ALL_REGIONS
gcloud compute regions describe asia-southeast1 --flatten=quotas \
  --format="table(quotas.metric,quotas.limit,quotas.usage)" | grep NVIDIA_L4
gcloud compute accelerator-types list --filter="name=nvidia-l4 AND zone~asia-southeast1"
gcloud compute images list --project=deeplearning-platform-release --no-standard-images \
  --filter="family~pytorch AND family~cu12" --format="value(family)" | sort -u
```

```bash
gcloud compute instances create VM_NAME \
  --project=PROJECT_ID \
  --zone=asia-southeast1-c \
  --machine-type=g2-standard-4 \
  --maintenance-policy=TERMINATE \
  --image-family=IMAGE_FAMILY \
  --image-project=deeplearning-platform-release \
  --boot-disk-size=100GB \
  --boot-disk-type=pd-balanced \
  --metadata=install-nvidia-driver=True
```

g2 machine types come with their L4 attached, so there's no `--accelerator` flag.

## Common errors

| Error | What it means | Fix |
|---|---|---|
| `Quota 'GPUS_ALL_REGIONS' exceeded. Limit: 0.0` or `NVIDIA_L4_GPUS` limit 0 | No GPU quota for the project or region | IAM & Admin → Quotas: request 1 for `GPUS_ALL_REGIONS` (global) and for the L4 quota in asia-southeast1, then wait for approval |
| `ZONE_RESOURCE_POOL_EXHAUSTED` (on start or create) | No free L4 in that zone right now | Retry in a few minutes; if it persists, create the VM in another asia-southeast1 zone that lists `nvidia-l4` (quota is per region) |
| `nvidia-smi` fails, or the run says `CUDA is not available` | The NVIDIA driver isn't installed or loaded yet | On a fresh Deep Learning image, wait a few minutes after first boot, then `sudo reboot` once. If it still fails, recreate the VM from a Deep Learning image with `install-nvidia-driver=True` |
| `torch changed during install` or `the installer put its own torch into .venv-train` | uv/pip replaced or shadowed the image's torch | Don't install torch yourself; `rm -rf .venv-train` and rerun the script. If it happens again, send the log |
| `this GPU has no bf16` | Not running on the L4 | Both models train in bf16 (D36); use the L4 VM |
| `HF_TOKEN is not set` | The token isn't in this shell | `read -s HF_TOKEN && export HF_TOKEN` (again in each new tmux window) |
| `fatal: Remote branch aryan-branch not found` | The branch isn't on GitHub yet | On your laptop: `git push -u origin aryan-branch` (step 0) |
| The VM powered off mid-run | The safety timer fired | Start the VM and rerun the same command (it resumes from the last pushed checkpoint); set a longer timer |
