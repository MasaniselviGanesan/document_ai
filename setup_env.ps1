# setup_env.ps1
# ===============
# One-time environment setup for Windows, run from inside the activated
# venv. Installs project dependencies while keeping every cache (pip AND
# Hugging Face) off the C: drive, to avoid the "not enough space on C:"
# failures.
#
# Usage (from an activated venv):
#     .\setup_env.ps1
#
# Override the target drive/folder if you don't want D:\ :
#     .\setup_env.ps1 -CacheRoot "E:\ai_cache"

param(
    [string]$CacheRoot = "D:\hf_cache"
)

$ErrorActionPreference = "Stop"

$PipCacheDir = Join-Path (Split-Path $CacheRoot -Parent) "pip_cache"
if (-not (Test-Path $CacheRoot))   { New-Item -ItemType Directory -Path $CacheRoot   | Out-Null }
if (-not (Test-Path $PipCacheDir)) { New-Item -ItemType Directory -Path $PipCacheDir | Out-Null }

# huggingface_hub / transformers / sentence-transformers / torch honor these
# too, but hf_env.py already sets them at runtime. Setting them here as well
# ensures `pip install` itself (and any first-run download it triggers,
# e.g. torch's own post-install checks) never touches C:.
$env:HF_CACHE_DIR = $CacheRoot
$env:PIP_CACHE_DIR = $PipCacheDir

Write-Host "Using HF_CACHE_DIR  = $($env:HF_CACHE_DIR)"
Write-Host "Using PIP_CACHE_DIR = $($env:PIP_CACHE_DIR)"
Write-Host ""

python -m pip install --upgrade pip
python -m pip install --cache-dir $PipCacheDir -r requirements.txt

Write-Host ""
Write-Host "Done. To make HF_CACHE_DIR permanent for this user account (so it's" -ForegroundColor Green
Write-Host "set even outside this venv/script), run once:" -ForegroundColor Green
Write-Host "    setx HF_CACHE_DIR `"$CacheRoot`"" -ForegroundColor Yellow
Write-Host "    setx PIP_CACHE_DIR `"$PipCacheDir`"" -ForegroundColor Yellow
