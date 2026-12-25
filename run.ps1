# Build the app if needed, then start it.
$ErrorActionPreference = 'Stop'

& (Join-Path $PSScriptRoot 'build.ps1') -SkipExe
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Push-Location $PSScriptRoot
try {
    cargo run --release --locked --quiet
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
