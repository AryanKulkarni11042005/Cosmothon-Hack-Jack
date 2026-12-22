# Running Quasar Training & Demo (`uv`)

## 1. AWS SageMaker Training Job (`ml.g5.xlarge` / `ml.g5.2xlarge` + CloudWatch Logs)

Run everything directly from this Windows terminal using `boto3` + SageMaker (`ap-south-1`, `100 GB` EBS): pulls `AryanKulkarni1104/quasar-sft` (`v1/`) by default (pass `--sft-hf-repo ""` to regenerate with `Qwen/Qwen3.5-9B`), builds the GPU FAISS RAG index, fine-tunes `Qwen/Qwen3.5-2B` (`bf16` LoRA), exports GGUF `Q8_0`/`Q4_K_M`, and pushes artifacts to `TearCake/quasar-artifacts`:

1. **Dry-run (verifies payload & code tarball without starting a job):**
   ```powershell
   uv run python -m aws.sagemaker_launch --dry-run
   ```

2. **Launch job and tail CloudWatch Logs live** (add `--spot` for lower cost or `--instance-type ml.g5.2xlarge`):
   ```powershell
   uv run python -m aws.sagemaker_launch --instance-type ml.g5.2xlarge --follow
   ```

3. **Check status / tail CloudWatch Logs for an existing job anytime:**
   ```powershell
   uv run python -m aws.watch_logs --job <job-name>
   aws logs tail /aws/sagemaker/TrainingJobs --log-stream-name-prefix <job-name> --follow --region ap-south-1
   ```

4. **Pull AWS-built RAG index & fine-tuned `2B` GGUFs locally:**
   ```powershell
   uv run python -m quasar.sync_hf pull --kind rag --repo TearCake/quasar-artifacts
   uv run python -m quasar.sync_hf pull --kind model --repo TearCake/quasar-artifacts
   ```

---

## 2. Local Demo App (`llama-server` + FastAPI + React UI)

Start `llama-server` + FastAPI + built UI on `http://127.0.0.1:8000` (auto-picks `quasar-2b-Q4_K_M.gguf` if present, otherwise base `Qwen3.5-2B-Q4_K_M.gguf`):
```powershell
powershell -ExecutionPolicy Bypass -File run_demo.ps1
```
