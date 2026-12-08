# Run every fetcher in --sample mode, in dependency order (eval sets first so fingerprints exist).
# Usage (from astro-data/):  powershell -ExecutionPolicy Bypass -File run_sample.ps1
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$steps = @(
  "src.fetch.eval_astrobench", "src.fetch.eval_astroqa", "src.fetch.eval_fingerprints",
  "src.fetch.catalogs_hyg", "src.fetch.catalogs_openngc", "src.fetch.general_chat",
  "src.fetch.arxiv", "src.fetch.orbit", "src.fetch.wikipedia", "src.fetch.nasa"
)
foreach ($m in $steps) {
  Write-Host "=== $m --sample ==="
  uv run python -m $m --sample
  if ($LASTEXITCODE -ne 0) { throw "$m failed with exit code $LASTEXITCODE" }
}
Write-Host "All sample fetchers finished. Outputs: data/processed/_sample, data/eval_locked/_sample"
