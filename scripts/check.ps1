[CmdletBinding()]
param()
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
Push-Location -LiteralPath $root
try {
    uv sync --locked
    if ($LASTEXITCODE -ne 0) { throw 'Dependency synchronization failed.' }
    New-Item -ItemType Directory -Path (Join-Path $root 'tmp') -Force | Out-Null
    $testDirectory = Join-Path $root ('tmp/tests-' + [guid]::NewGuid().ToString('N'))
    uv run --locked pytest -q -p no:cacheprovider --basetemp $testDirectory
    if ($LASTEXITCODE -ne 0) { throw 'Tests failed.' }
    uv run --locked ruff check src tests scripts
    if ($LASTEXITCODE -ne 0) { throw 'Ruff failed.' }
    uv run --locked mypy src
    if ($LASTEXITCODE -ne 0) { throw 'Mypy failed.' }
    uv run --locked smr --version
    if ($LASTEXITCODE -ne 0) { throw 'CLI smoke check failed.' }
    Write-Output 'SMR_CHECKS_OK'
} finally {
    Pop-Location
}
