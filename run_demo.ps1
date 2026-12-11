# Start Quasar demo locally: llama-server (port 8080) + FastAPI + built frontend (port 8000).
$ErrorActionPreference = "Stop"

$wingetLinks = Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Links"
if ((Test-Path $wingetLinks) -and ($env:PATH -notlike "*$wingetLinks*")) {
    $env:PATH = "$wingetLinks;$env:PATH"
}

$llamaCmd = Get-Command llama-server -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty Source
if (-not $llamaCmd) {
    $llamaCmd = Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages" -Recurse -Filter "llama-server.exe" -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty FullName
}
$gguf = @(
    "data\models\gguf\quasar-2b-Q4_K_M.gguf",
    "data\models\gguf\Qwen3.5-2B-Q4_K_M.gguf"
) | Where-Object { Test-Path $_ } | Select-Object -First 1

$llamaProc = $null
if ($llamaCmd -and $gguf) {
    $llamaArgs = @(
        "-m", $gguf,
        "--port", "8080",
        "--alias", "quasar-2b",
        "--jinja",
        "--reasoning", "off",
        "-c", "4096"
    )
    $chosenDev = $env:QUASAR_LLAMA_DEVICE
    if (-not $chosenDev) {
        $devList = & $llamaCmd --list-devices 2>$null
        $discrete = $devList | Where-Object { $_ -match "^\s*(CUDA\d+|Vulkan\d+):.*(NVIDIA|GeForce|RTX|GTX|Radeon|RX )" } | Select-Object -First 1
        if ($discrete -match "^\s*([^:\s]+):") {
            $chosenDev = $Matches[1]
        }
    }
    if ($chosenDev) {
        Write-Host "Starting llama-server with $gguf on http://127.0.0.1:8080 (device: $chosenDev)..."
        $llamaArgs += @("--device", $chosenDev, "-ngl", "all")
    } else {
        Write-Warning "No discrete GPU found; starting llama-server on CPU (-ngl 0) to avoid iGPU Vulkan errors."
        $llamaArgs += @("-ngl", "0")
    }
    $llamaProc = Start-Process -FilePath $llamaCmd -ArgumentList $llamaArgs -PassThru -NoNewWindow
} else {
    Write-Warning "llama-server or GGUF missing; starting FastAPI in tool/RAG fallback mode."
}

try {
    Write-Host "Starting FastAPI + UI at http://127.0.0.1:8000 ..."
    uv run uvicorn quasar.backend.app:app --host 0.0.0.0 --port 8000
} finally {
    if ($llamaProc -and -not $llamaProc.HasExited) {
        Stop-Process -Id $llamaProc.Id -Force
    }
}
