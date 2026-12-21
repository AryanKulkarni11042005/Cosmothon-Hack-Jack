# Start Quasar demo locally: llama-server for Quasar 2B (port 8080) and Quasar Mini 0.8B (port 8081), then FastAPI +
# built frontend (port 8000). The UI's model picker switches between them; a model whose GGUF is missing shows offline.
$ErrorActionPreference = "Stop"

$wingetLinks = Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Links"
if ((Test-Path $wingetLinks) -and ($env:PATH -notlike "*$wingetLinks*")) {
    $env:PATH = "$wingetLinks;$env:PATH"
}

$llamaCmd = Get-Command llama-server -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty Source
if (-not $llamaCmd) {
    $llamaCmd = Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages" -Recurse -Filter "llama-server.exe" -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty FullName
}

# Device: QUASAR_LLAMA_DEVICE, else the first discrete GPU, else CPU (avoids iGPU Vulkan errors).
$chosenDev = $env:QUASAR_LLAMA_DEVICE
if ($llamaCmd -and -not $chosenDev) {
    $devList = & $llamaCmd --list-devices 2>$null
    $discrete = $devList | Where-Object { $_ -match "^\s*(CUDA\d+|Vulkan\d+):.*(NVIDIA|GeForce|RTX|GTX|Radeon|RX )" } | Select-Object -First 1
    if ($discrete -match "^\s*([^:\s]+):") {
        $chosenDev = $Matches[1]
    }
}

function Test-PortFree([int]$Port) {
    try {
        $listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, $Port)
        $listener.Start()
        $listener.Stop()
        return $true
    } catch {
        return $false
    }
}

function Find-FreePort([int]$StartPort, [int[]]$Exclude = @()) {
    foreach ($p in $StartPort..($StartPort + 20)) {
        if (($Exclude -notcontains $p) -and (Test-PortFree $p)) { return $p }
    }
    return $StartPort
}

function Start-Llama([string[]]$candidates, [int]$port, [string]$alias) {
    $gguf = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $gguf) {
        Write-Warning "$alias GGUF not found ($($candidates -join ', ')); it will show as offline in the UI."
        return $null
    }
    $llamaArgs = @("-m", $gguf, "--port", "$port", "--alias", $alias, "--jinja", "--reasoning", "off", "-c", "8192")
    if ($chosenDev) {
        $llamaArgs += @("--device", $chosenDev, "-ngl", "all")
    } else {
        $llamaArgs += @("-ngl", "0")
    }
    Write-Host "Starting $alias ($gguf) on http://127.0.0.1:$port (device: $(if ($chosenDev) { $chosenDev } else { 'CPU' }))..."
    return Start-Process -FilePath $llamaCmd -ArgumentList $llamaArgs -PassThru -NoNewWindow
}

$procs = @()
if ($llamaCmd) {
    $port2b = if ($env:QUASAR_LLAMA_PORT) { [int]$env:QUASAR_LLAMA_PORT } else { Find-FreePort 8080 }
    $portMini = if ($env:QUASAR_MINI_LLAMA_PORT) { [int]$env:QUASAR_MINI_LLAMA_PORT } else { Find-FreePort 8081 @($port2b) }
    $env:QUASAR_LLM_URL = "http://127.0.0.1:$port2b/v1"
    $env:QUASAR_MINI_LLM_URL = "http://127.0.0.1:$portMini/v1"
    $procs += Start-Llama @("data\models\gguf\quasar-2b-Q4_K_M.gguf", "data\models\gguf\Qwen3.5-2B-Q4_K_M.gguf") $port2b "quasar-2b"
    $procs += Start-Llama @("data\models\quasar-mini\v1\gguf\quasar-mini-0.8b-v1.Q4_K_M.gguf", "data\models\quasar-mini\v1\gguf\quasar-mini-0.8b-v1.Q8_0.gguf") $portMini "quasar-mini-0.8b"
} else {
    Write-Warning "llama-server not found; starting FastAPI in tool/RAG fallback mode."
}

try {
    $bindHost = if ($env:QUASAR_HOST) { $env:QUASAR_HOST } else { "127.0.0.1" }
    Write-Host "Starting FastAPI + UI at http://${bindHost}:8000 (set QUASAR_HOST=0.0.0.0 for LAN/phone access)..."
    uv run uvicorn quasar.backend.app:app --host $bindHost --port 8000
} finally {
    foreach ($p in $procs) {
        if ($p -and -not $p.HasExited) {
            Stop-Process -Id $p.Id -Force
        }
    }
}
