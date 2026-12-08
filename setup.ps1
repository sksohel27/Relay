# Relay - Windows Local Setup Script (8 GB RAM Laptop Friendly)
# Uses exact pre-installed local models: qwen3:4b (text) and glm-ocr:q8_0 (OCR).
# Usage: .\setup.ps1 [-LowMemory] [-SkipModels] [-ForceReinstall]
param(
    [switch]$SkipModels,
    [switch]$LowMemory,
    [switch]$ForceReinstall
)

$ErrorActionPreference = "Stop"
Write-Host "=== Relay Setup (Local Ollama | 8 GB RAM Optimized) ===" -ForegroundColor Cyan

function Assert-LastExitCode {
    param([string]$StepName)
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[FAILED] $StepName exited with code $LASTEXITCODE." -ForegroundColor Red
        exit $LASTEXITCODE
    }
}

function Set-DotEnvKey {
    param(
        [string]$Path,
        [string]$Key,
        [string]$Value
    )
    $lines = if (Test-Path $Path) { @(Get-Content -Path $Path -Encoding UTF8) } else { @() }
    $pattern = "^\s*$([regex]::Escape($Key))\s*="
    $updated = $false
    for ($i = 0; $i -lt $lines.Count; $i++) {
        if ($lines[$i] -match $pattern) {
            $lines[$i] = "$Key=$Value"
            $updated = $true
        }
    }
    if (-not $updated) {
        $lines += "$Key=$Value"
    }
    Set-Content -Path $Path -Value $lines -Encoding UTF8
}

function Get-DotEnvKey {
    param(
        [string]$Path,
        [string]$Key
    )
    if (-not (Test-Path $Path)) { return $null }
    $pattern = "^\s*$([regex]::Escape($Key))\s*=\s*(.*)$"
    foreach ($line in Get-Content -Path $Path -Encoding UTF8) {
        if ($line -match $pattern) {
            return $Matches[1].Trim().Trim('"').Trim("'")
        }
    }
    return $null
}

# 1. Verify Python & Node
$py = Get-Command python -ErrorAction SilentlyContinue
if (-not $py) { $py = Get-Command python3 -ErrorAction SilentlyContinue }
if (-not $py) {
    Write-Host "[FAILED] Python 3.11+ is required. Install from https://www.python.org/downloads/ and re-run." -ForegroundColor Red
    exit 1
}
$node = Get-Command node -ErrorAction SilentlyContinue
if (-not $node) {
    Write-Host "[FAILED] Node.js 20+ is required. Install from https://nodejs.org/ and re-run." -ForegroundColor Red
    exit 1
}

# 2. Create Python virtual environment and install dependencies
if (-not (Test-Path ".venv")) {
    Write-Host "[1/5] Creating Python virtual environment (.venv)..." -ForegroundColor Yellow
    & $py.Source -m venv .venv
    Assert-LastExitCode "Creating Python virtual environment"
} else {
    Write-Host "[1/5] Reusing existing .venv" -ForegroundColor Green
}

$venvPy = ".\.venv\Scripts\python.exe"
$venvPip = ".\.venv\Scripts\pip.exe"
if (-not (Test-Path $venvPy)) {
    Write-Host "[FAILED] Expected $venvPy inside .venv but it was not found." -ForegroundColor Red
    exit 1
}

$pyStamp = ".venv\.relay_req_hash"
$reqHash = (Get-FileHash "relay\requirements.txt" -Algorithm SHA256).Hash
if ($ForceReinstall -or -not (Test-Path $pyStamp) -or ((Get-Content $pyStamp -Raw).Trim() -ne $reqHash)) {
    Write-Host "[2/5] Installing Python backend packages (relay\requirements.txt)..." -ForegroundColor Yellow
    & $venvPy -m pip install --upgrade pip --quiet
    Assert-LastExitCode "Upgrading pip"
    & $venvPip install -r relay\requirements.txt
    Assert-LastExitCode "Installing Python dependencies from relay\requirements.txt"
    Set-Content -Path $pyStamp -Value $reqHash -Encoding ASCII
} else {
    Write-Host "[2/5] Python packages already up to date (use -ForceReinstall to reinstall)" -ForegroundColor Green
}

# 3. Install Node.js frontend/proxy dependencies
$npmStamp = "node_modules\.relay_pkg_hash"
$pkgHash = (Get-FileHash "package.json" -Algorithm SHA256).Hash
if ($ForceReinstall -or -not (Test-Path "node_modules") -or -not (Test-Path $npmStamp) -or ((Get-Content $npmStamp -Raw).Trim() -ne $pkgHash)) {
    Write-Host "[3/5] Installing Node.js packages..." -ForegroundColor Yellow
    npm install
    Assert-LastExitCode "npm install"
    Set-Content -Path $npmStamp -Value $pkgHash -Encoding ASCII
} else {
    Write-Host "[3/5] Node.js packages already up to date (use -ForceReinstall to reinstall)" -ForegroundColor Green
}

# 4. Seed or update .env using canonical backend variable names
if (-not (Test-Path ".env")) {
    if (Test-Path ".env.example") {
        Copy-Item ".env.example" ".env"
        Write-Host "[4/5] Created .env from .env.example" -ForegroundColor Green
    } else {
        New-Item -ItemType File -Path ".env" -Force | Out-Null
        Write-Host "[4/5] Created new .env" -ForegroundColor Green
    }
} else {
    Write-Host "[4/5] Updating existing .env in place (preserving custom model selections)" -ForegroundColor Green
}

# Mandatory local-only & single-model residency keys
Set-DotEnvKey -Path ".env" -Key "OLLAMA_HOST" -Value "http://127.0.0.1:11434"
Set-DotEnvKey -Path ".env" -Key "OLLAMA_MAX_LOADED_MODELS" -Value "1"
Set-DotEnvKey -Path ".env" -Key "OLLAMA_NUM_PARALLEL" -Value "1"
Set-DotEnvKey -Path ".env" -Key "OLLAMA_NO_CLOUD" -Value "1"
Set-DotEnvKey -Path ".env" -Key "MAX_CONCURRENT_INFERENCE" -Value "1"
Set-DotEnvKey -Path ".env" -Key "CLOUD_ENABLED" -Value "false"
Set-DotEnvKey -Path ".env" -Key "AUTO_SEND_ENABLED" -Value "false"
Set-DotEnvKey -Path ".env" -Key "TEMPERATURE" -Value "0"
Set-DotEnvKey -Path ".env" -Key "THINK_MODE" -Value "false"
Set-DotEnvKey -Path ".env" -Key "MAX_RETRIES" -Value "2"
Set-DotEnvKey -Path ".env" -Key "REQUEST_TIMEOUT_SECONDS" -Value "120"
Set-DotEnvKey -Path ".env" -Key "OCR_CONTEXT_LENGTH" -Value "4096"
Set-DotEnvKey -Path ".env" -Key "OCR_MAX_OUTPUT_TOKENS" -Value "2048"

# Default exact pre-installed models without silently forcing legacy model names
$existingText = Get-DotEnvKey -Path ".env" -Key "TEXT_MODEL"
if (-not $existingText) {
    Set-DotEnvKey -Path ".env" -Key "TEXT_MODEL" -Value "qwen3:4b"
}
$existingOcr = Get-DotEnvKey -Path ".env" -Key "OCR_MODEL"
if (-not $existingOcr) {
    Set-DotEnvKey -Path ".env" -Key "OCR_MODEL" -Value "glm-ocr:q8_0"
}
$existingFallback = Get-DotEnvKey -Path ".env" -Key "FALLBACK_MODEL"
if ($null -eq $existingFallback) {
    Set-DotEnvKey -Path ".env" -Key "FALLBACK_MODEL" -Value ""
}

# Apply low_memory defaults (default profile is low_memory; -LowMemory never replaces TEXT_MODEL)
$modeToSet = if ($LowMemory) { "low_memory" } else { (Get-DotEnvKey -Path ".env" -Key "HARDWARE_MODE") }
if (-not $modeToSet) { $modeToSet = "low_memory" }
Set-DotEnvKey -Path ".env" -Key "HARDWARE_MODE" -Value $modeToSet
if ($LowMemory -or $modeToSet -eq "low_memory") {
    Set-DotEnvKey -Path ".env" -Key "TEXT_CONTEXT_LENGTH" -Value "2048"
    Set-DotEnvKey -Path ".env" -Key "LOW_MEMORY_CONTEXT_LENGTH" -Value "2048"
    Set-DotEnvKey -Path ".env" -Key "OLLAMA_CONTEXT_LENGTH" -Value "2048"
    Write-Host "      Applied low_memory profile (ctx=2048, OCR ctx=4096, think=false; kept configured models)." -ForegroundColor Cyan
}

# Apply additive SQLite database migrations (always preserves existing relay.db data)
& $venvPy -c "from relay.config import RelayConfig; from relay.database import Database; cfg=RelayConfig(); cfg.db_path.parent.mkdir(parents=True, exist_ok=True); db=Database(cfg.db_path); db.migrate(); print('SQLite ready (migrations applied safely) at', cfg.db_path)"
Assert-LastExitCode "SQLite migration initialization"

# 5. Verify pre-installed Ollama models (never pull unrequested extra models)
$env:OLLAMA_HOST = "http://127.0.0.1:11434"
$env:OLLAMA_NO_CLOUD = "1"
$env:OLLAMA_MAX_LOADED_MODELS = "1"
$env:OLLAMA_NUM_PARALLEL = "1"
$env:OLLAMA_CONTEXT_LENGTH = "2048"

$configuredText = Get-DotEnvKey -Path ".env" -Key "TEXT_MODEL"
if (-not $configuredText) { $configuredText = "qwen3:4b" }
$configuredOcr = Get-DotEnvKey -Path ".env" -Key "OCR_MODEL"
if (-not $configuredOcr) { $configuredOcr = "glm-ocr:q8_0" }

if (-not $SkipModels) {
    $ollama = Get-Command ollama -ErrorAction SilentlyContinue
    if ($ollama) {
        Write-Host "[5/5] Checking local Ollama models ($configuredText, $configuredOcr)..." -ForegroundColor Yellow
        $installedText = ""
        try {
            $installedText = (& ollama list 2>$null | Out-String)
        } catch {}

        foreach ($mdl in @($configuredText, $configuredOcr)) {
            if ($installedText -match "(?m)^$([regex]::Escape($mdl))\b") {
                Write-Host "      [OK] Already installed: $mdl" -ForegroundColor Green
            } else {
                Write-Host "      [INFO] Not found locally: $mdl - pulling now..." -ForegroundColor Yellow
                & ollama pull $mdl
                Assert-LastExitCode "ollama pull $mdl"
            }
        }
        Write-Host "NOTE: If Ollama Desktop was already running, start with .\start.ps1 -Mode low_memory -RestartOllama so single-model memory guards apply." -ForegroundColor Yellow
    } else {
        Write-Warning "[5/5] Ollama CLI not found. Install from https://ollama.com/ and ensure $configuredText and $configuredOcr are available."
    }
} else {
    Write-Host "[5/5] Skipped Ollama model check/pull (-SkipModels). Relay will use your existing local models." -ForegroundColor Gray
}

Write-Host "`nSetup complete. Next step: run .\start.ps1 -Mode low_memory and open http://127.0.0.1:3000" -ForegroundColor Cyan
