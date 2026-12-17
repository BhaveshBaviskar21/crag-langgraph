# CRAG service launcher.
#   .\run.ps1 setup     create .venv and install deps
#   .\run.ps1 test      run the pytest suite (no API keys needed)
#   .\run.ps1 offline   serve on :8080 with fake LLM/search/vector store (no keys)
#   .\run.ps1 real      serve on :8080 with OpenAI + Tavily + local Chroma (keys in .env)
#   .\run.ps1 docker    docker compose up --build (app + Chroma server; keys in .env)
#   .\run.ps1 smoke     smoke-test whatever is running on :8080
param([Parameter(Position = 0)][string]$Mode = "help")

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

function Assert-Venv { if (-not (Test-Path $py)) { throw "No .venv yet - run: .\run.ps1 setup" } }

function Assert-Keys {
    if (-not (Test-Path .env)) { Copy-Item .env.example .env }
    $envText = Get-Content .env -Raw
    if ($envText -match "OPENAI_API_KEY=sk-\.\.\." -or $envText -match "TAVILY_API_KEY=tvly-\.\.\.") {
        throw "Put your real OPENAI_API_KEY and TAVILY_API_KEY in .env first."
    }
}

switch ($Mode) {
    "setup" {
        python -m venv .venv
        & $py -m pip install --upgrade pip
        & $py -m pip install -r requirements-dev.txt
        if (-not (Test-Path .env)) { Copy-Item .env.example .env }
    }
    "test"    { Assert-Venv; & $py -m pytest -v }
    "offline" { Assert-Venv; & $py scripts\offline_server.py 8080 }
    "real"    { Assert-Venv; Assert-Keys; & $py -m uvicorn app.api.main:app --host 127.0.0.1 --port 8080 }
    "docker"  { Assert-Keys; docker compose --env-file .env up --build }
    "smoke"   { Assert-Venv; & $py scripts\smoke_test.py http://localhost:8080 }
    default   { Get-Content $PSCommandPath -TotalCount 8 }
}
