# Relay - Windows Local Start Script (8 GB RAM Laptop Friendly)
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

# Parse .env into a local hashtable ONLY (never export into process env so SQLite app_settings
# strictly outrank .env and code defaults; explicit caller OS env vars retain top precedence).
$dotEnv = @{}
if (Test-Path ".env") {
    Get-Content ".env" -Encoding UTF8 | ForEach-Object {
        $line = $_.Trim()
        if ($line -and -not $line.StartsWith("#") -and $line.Contains("=")) {
            $parts = $line.Split("=", 2)
            $k = $parts[0].Trim()
            $v = $parts[1].Trim().Trim('"').Trim("'")
            if ($k -and $v -ne "") {
                $dotEnv[$k] = $v
            }
        }
    }
}

function Get-EffectiveSetting {
    param([string]$Key, [string]$Default)
    $osVal = [Environment]::GetEnvironmentVariable($Key, "Process")
    if ($null -ne $osVal -and $osVal -ne "") { return $osVal }
    if ($dotEnv.ContainsKey($Key) -and $dotEnv[$Key] -ne "") { return $dotEnv[$Key] }
    return $Default
}

# Only apply HARDWARE_MODE into the process env when the user explicitly passed -Mode CLI flag
if ($Mode) {
    $cliMode = if ($Mode -eq "cpu_only") { "cpu" } else { $Mode }
    [Environment]::SetEnvironmentVariable("HARDWARE_MODE", $cliMode, "Process")
    if ($cliMode -eq "cpu") {
        [Environment]::SetEnvironmentVariable("OLLAMA_NUM_GPU", "0", "Process")
    }
}

$displayHost = Get-EffectiveSetting "HOST" "127.0.0.1"
$displayPort = Get-EffectiveSetting "PORT" "3000"
$ollamaHost = Get-EffectiveSetting "OLLAMA_HOST" "http://127.0.0.1:11434"
$ollamaMaxLoaded = Get-EffectiveSetting "OLLAMA_MAX_LOADED_MODELS" "1"
$ollamaNumParallel = Get-EffectiveSetting "OLLAMA_NUM_PARALLEL" "1"
$ollamaContext = Get-EffectiveSetting "OLLAMA_CONTEXT_LENGTH" (Get-EffectiveSetting "LOW_MEMORY_CONTEXT_LENGTH" "2048")
$effectiveMode = Get-EffectiveSetting "HARDWARE_MODE" "low_memory"
$displayTextModel = Get-EffectiveSetting "TEXT_MODEL" "qwen3:4b"
$displayOcrModel = Get-EffectiveSetting "OCR_MODEL" "glm-ocr:q8_0"

Write-Host "=== Starting Relay (mode_default=$effectiveMode, default_text_model=$displayTextModel, default_ocr_model=$displayOcrModel; persisted SQLite settings take precedence over .env) ===" -ForegroundColor Cyan

# Optional explicit Ollama restart so server-side memory env vars take effect for Ollama daemon only
$ollamaCmd = Get-Command ollama -ErrorAction SilentlyContinue
if ($RestartOllama -and $ollamaCmd) {
    Write-Host "Restarting local Ollama daemon with OLLAMA_MAX_LOADED_MODELS=$ollamaMaxLoaded, OLLAMA_NUM_PARALLEL=$ollamaNumParallel, OLLAMA_CONTEXT_LENGTH=$ollamaContext..." -ForegroundColor Yellow
    Get-Process -Name "ollama*" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    Start-Sleep -Seconds 2
}

$ollamaOnline = $false
try {
    $resp = Invoke-RestMethod -Uri "$ollamaHost/api/tags" -TimeoutSec 2
    $count = if ($resp.models) { $resp.models.Count } else { 0 }
    $ollamaOnline = $true
    Write-Host "[OK] Local Ollama already running at $ollamaHost ($count model(s) installed)" -ForegroundColor Green
    if (-not $RestartOllama) {
        Write-Host "     NOTE: Existing Ollama process keeps the env vars it started with. Re-run with -RestartOllama if you changed OLLAMA_MAX_LOADED_MODELS, OLLAMA_NUM_PARALLEL, or OLLAMA_CONTEXT_LENGTH." -ForegroundColor Gray
    }
} catch {
    if ($ollamaCmd) {
        Write-Host "Starting local Ollama daemon with single-model memory guards..." -ForegroundColor Yellow
        $prevMaxLoaded = [Environment]::GetEnvironmentVariable("OLLAMA_MAX_LOADED_MODELS", "Process")
        $prevNumParallel = [Environment]::GetEnvironmentVariable("OLLAMA_NUM_PARALLEL", "Process")
        $prevNoCloud = [Environment]::GetEnvironmentVariable("OLLAMA_NO_CLOUD", "Process")
        $prevCtx = [Environment]::GetEnvironmentVariable("OLLAMA_CONTEXT_LENGTH", "Process")
        try {
            [Environment]::SetEnvironmentVariable("OLLAMA_MAX_LOADED_MODELS", $ollamaMaxLoaded, "Process")
            [Environment]::SetEnvironmentVariable("OLLAMA_NUM_PARALLEL", $ollamaNumParallel, "Process")
            [Environment]::SetEnvironmentVariable("OLLAMA_NO_CLOUD", (Get-EffectiveSetting "OLLAMA_NO_CLOUD" "1"), "Process")
            [Environment]::SetEnvironmentVariable("OLLAMA_CONTEXT_LENGTH", $ollamaContext, "Process")
            Start-Process -FilePath $ollamaCmd.Source -ArgumentList "serve" -WindowStyle Hidden
        } finally {
            [Environment]::SetEnvironmentVariable("OLLAMA_MAX_LOADED_MODELS", $prevMaxLoaded, "Process")
            [Environment]::SetEnvironmentVariable("OLLAMA_NUM_PARALLEL", $prevNumParallel, "Process")
            [Environment]::SetEnvironmentVariable("OLLAMA_NO_CLOUD", $prevNoCloud, "Process")
            [Environment]::SetEnvironmentVariable("OLLAMA_CONTEXT_LENGTH", $prevCtx, "Process")
        }
        for ($i = 0; $i -lt 10; $i++) {
            Start-Sleep -Milliseconds 500
            try {
                $resp = Invoke-RestMethod -Uri "$ollamaHost/api/tags" -TimeoutSec 2
                $ollamaOnline = $true
                Write-Host "[OK] Started Ollama at $ollamaHost with OLLAMA_MAX_LOADED_MODELS=$ollamaMaxLoaded, OLLAMA_NUM_PARALLEL=$ollamaNumParallel." -ForegroundColor Green
                break
            } catch {}
        }
    }
    if (-not $ollamaOnline) {
        Write-Warning "Ollama is not reachable at $ollamaHost. Start Ollama Desktop or run 'ollama serve' for live LLM/OCR inference."
    }
}

Write-Host "Launching UI & API proxy at http://$displayHost`:$displayPort (Python backend on loopback 127.0.0.1)..." -ForegroundColor Yellow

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
