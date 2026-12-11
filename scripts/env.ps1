# Run this first in a new terminal:  . .\scripts\env.ps1
# Activates the virtual environment and keeps caches inside the project drive
# (useful if your C: drive is short on space).
$root = Split-Path $PSScriptRoot -Parent
$cache = Join-Path $root ".cache"
New-Item -ItemType Directory -Force $cache | Out-Null
$env:PIP_CACHE_DIR = Join-Path $cache "pip"
$env:HF_HOME       = Join-Path $cache "hf"
$env:TORCH_HOME    = Join-Path $cache "torch"
& (Join-Path $root ".venv\Scripts\Activate.ps1")
