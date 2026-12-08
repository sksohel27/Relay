# Relay — Windows Local Start Script (8 GB RAM Laptop Friendly)
# Configures canonical env vars matching relay/config.py, applies Ollama server-side
# memory guards (starting `ollama serve` if offline, or warning to restart if already running),
# and launches Express proxy (127.0.0.1:3000) + authoritative Python backend (127.0.0.1:8000).
# Preserves your existing relay.db and configured models (default: qwen3:4b + glm-ocr:q8_0).
param(
    [ValidateSet("auto", "cpu", "low_memory", "gpu", "cpu_only")]
    [string]$Mode = "",
    [switch]$RestartOllama,
    [switch]$Prod
)

$ErrorActionPreference = "Stop"

function Assert-LastExitCode {
    param([string]$StepName)
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[FAILED] $StepName exited with code $LASTEXITCODE." -ForegroundColor Red
        exit $LASTEXITCODE
    }
}

# Load .env WITHOUT overriding explicit caller environment variables
if (Test-Path ".env") {
    Get-Content ".env" -Encoding UTF8 | ForEach-Object {
        $line = $_.Trim()
        if ($line -and -not $line.StartsWith("#") -and $line.Contains("=")) {
            $parts = $line.Split("=", 2)
            $k = $parts[0].Trim()
            $v = $parts[1].Trim().Trim('"').Trim("'")
            if ($k -and $null -eq [Environment]::GetEnvironmentVariable($k, "Process")) {
                [Environment]::SetEnvironmentVariable($k, $v, "Process")
            }
        }
    }
}

# Resolve canonical HARDWARE_MODE (CLI -Mode > explicit env > .env > low_memory)
$effectiveMode = if ($Mode) { $Mode } elseif ($env:HARDWARE_MODE) { $env:HARDWARE_MODE } else { "low_memory" }
if ($effectiveMode -eq "cpu_only") { $effectiveMode = "cpu" }

# Apply canonical environment variables (never swap user-selected models)
if (-not $env:HOST) { $env:HOST = "127.0.0.1" }
if (-not $env:PORT) { $env:PORT = "3000" }
if (-not $env:OLLAMA_HOST) { $env:OLLAMA_HOST = "http://127.0.0.1:11434" }
if (-not $env:OLLAMA_MAX_LOADED_MODELS) { $env:OLLAMA_MAX_LOADED_MODELS = "1" }
if (-not $env:OLLAMA_NUM_PARALLEL) { $env:OLLAMA_NUM_PARALLEL = "1" }
if (-not $env:OLLAMA_NO_CLOUD) { $env:OLLAMA_NO_CLOUD = "1" }
if (-not $env:MAX_CONCURRENT_INFERENCE) { $env:MAX_CONCURRENT_INFERENCE = "1" }
if (-not $env:CLOUD_ENABLED) { $env:CLOUD_ENABLED = "false" }
if (-not $env:AUTO_SEND_ENABLED) { $env:AUTO_SEND_ENABLED = "false" }
if (-not $env:TEXT_MODEL) { $env:TEXT_MODEL = "qwen3:4b" }
if (-not $env:OCR_MODEL) { $env:OCR_MODEL = "glm-ocr:q8_0" }
if ($null -eq [Environment]::GetEnvironmentVariable("FALLBACK_MODEL", "Process")) {
    $env:FALLBACK_MODEL = ""
}
if (-not $env:THINK_MODE) { $env:THINK_MODE = "false" }
if (-not $env:TEMPERATURE) { $env:TEMPERATURE = "0" }
if (-not $env:MAX_RETRIES) { $env:MAX_RETRIES = "2" }
if (-not $env:REQUEST_TIMEOUT_SECONDS) { $env:REQUEST_TIMEOUT_SECONDS = "120" }
if (-not $env:LOW_MEMORY_CONTEXT_LENGTH) { $env:LOW_MEMORY_CONTEXT_LENGTH = "2048" }
if (-not $env:TEXT_CONTEXT_LENGTH) { $env:TEXT_CONTEXT_LENGTH = "2048" }
if (-not $env:OCR_CONTEXT_LENGTH) { $env:OCR_CONTEXT_LENGTH = "4096" }
if (-not $env:OCR_MAX_OUTPUT_TOKENS) { $env:OCR_MAX_OUTPUT_TOKENS = "2048" }

$env:HARDWARE_MODE = $effectiveMode
if ($effectiveMode -eq "cpu") {
    $env:OLLAMA_NUM_GPU = "0"
    if (-not $env:OLLAMA_CONTEXT_LENGTH) { $env:OLLAMA_CONTEXT_LENGTH = $env:TEXT_CONTEXT_LENGTH }
} elseif ($effectiveMode -eq "low_memory") {
    if ($Mode -eq "low_memory") {
        # Tighten context budgets only — never replace TEXT_MODEL or OCR_MODEL
        $env:TEXT_CONTEXT_LENGTH = "2048"
        $env:LOW_MEMORY_CONTEXT_LENGTH = "2048"
    }
    $env:OLLAMA_CONTEXT_LENGTH = $env:LOW_MEMORY_CONTEXT_LENGTH
} else {
    if (-not $env:OLLAMA_CONTEXT_LENGTH) { $env:OLLAMA_CONTEXT_LENGTH = $env:TEXT_CONTEXT_LENGTH }
}

Write-Host "=== Starting Relay (HARDWARE_MODE=$effectiveMode, TEXT_MODEL=$($env:TEXT_MODEL), OCR_MODEL=$($env:OCR_MODEL), think=$($env:THINK_MODE), text_ctx=$($env:TEXT_CONTEXT_LENGTH), ocr_ctx=$($env:OCR_CONTEXT_LENGTH)) ===" -ForegroundColor Cyan

# Optional explicit Ollama restart so server-side memory env vars take effect
$ollamaCmd = Get-Command ollama -ErrorAction SilentlyContinue
if ($RestartOllama -and $ollamaCmd) {
    Write-Host "Restarting local Ollama daemon with OLLAMA_MAX_LOADED_MODELS=$($env:OLLAMA_MAX_LOADED_MODELS), OLLAMA_NUM_PARALLEL=$($env:OLLAMA_NUM_PARALLEL), OLLAMA_CONTEXT_LENGTH=$($env:OLLAMA_CONTEXT_LENGTH)..." -ForegroundColor Yellow
    Get-Process -Name "ollama*" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    Start-Sleep -Seconds 2
}

$ollamaOnline = $false
try {
    $resp = Invoke-RestMethod -Uri "$($env:OLLAMA_HOST)/api/tags" -TimeoutSec 2
    $count = if ($resp.models) { $resp.models.Count } else { 0 }
    $ollamaOnline = $true
    Write-Host "[OK] Local Ollama already running at $($env:OLLAMA_HOST) ($count model(s) installed)" -ForegroundColor Green
    if (-not $RestartOllama) {
        Write-Host "     NOTE: Existing Ollama process keeps the env vars it started with. Re-run with -RestartOllama if you changed OLLAMA_MAX_LOADED_MODELS, OLLAMA_NUM_PARALLEL, or OLLAMA_CONTEXT_LENGTH." -ForegroundColor Gray
    }
} catch {
    if ($ollamaCmd) {
        Write-Host "Starting local Ollama daemon with single-model memory guards..." -ForegroundColor Yellow
        Start-Process -FilePath $ollamaCmd.Source -ArgumentList "serve" -WindowStyle Hidden
        for ($i = 0; $i -lt 10; $i++) {
            Start-Sleep -Milliseconds 500
            try {
                $resp = Invoke-RestMethod -Uri "$($env:OLLAMA_HOST)/api/tags" -TimeoutSec 2
                $ollamaOnline = $true
                Write-Host "[OK] Started Ollama at $($env:OLLAMA_HOST) with OLLAMA_MAX_LOADED_MODELS=$($env:OLLAMA_MAX_LOADED_MODELS), OLLAMA_NUM_PARALLEL=$($env:OLLAMA_NUM_PARALLEL)." -ForegroundColor Green
                break
            } catch {}
        }
    }
    if (-not $ollamaOnline) {
        Write-Warning "Ollama is not reachable at $($env:OLLAMA_HOST). Start Ollama Desktop or run 'ollama serve' for live LLM/OCR inference."
    }
}

Write-Host "Launching UI & API proxy at http://$($env:HOST):$($env:PORT) (Python backend on loopback 127.0.0.1)..." -ForegroundColor Yellow

if ($Prod) {
    if (-not (Test-Path "dist")) {
        npm run build
        Assert-LastExitCode "npm run build"
    }
    npm start
    Assert-LastExitCode "npm start"
} else {
    npm run dev
    Assert-LastExitCode "npm run dev"
}
