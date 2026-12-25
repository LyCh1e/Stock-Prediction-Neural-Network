# Prepare everything the app needs: Python packages in .venv, then the release build.
# Safe to run again at any time; finished steps are skipped.
# On Windows it also creates StockPredictor.exe.
# Kept to plain ASCII and Windows PowerShell 5.1 features.
$ErrorActionPreference = 'Stop'

function Fail($message) {
    Write-Host "Error: $message" -ForegroundColor Red
    exit 1
}

# Whether a command runs successfully, without showing its output.
function Test-Run($command, $arguments) {
    if (-not (Get-Command $command -ErrorAction SilentlyContinue)) { return $false }
    # Windows PowerShell treats redirected error output as an exception under 'Stop'.
    $ErrorActionPreference = 'Continue'
    & $command @arguments *> $null
    return $LASTEXITCODE -eq 0
}

Push-Location $PSScriptRoot
try {
    if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
        Fail 'Rust was not found. Install it from https://rustup.rs and open a new terminal.'
    }

    if ($env:STOCK_PREDICTOR_PYTHON) {
        Write-Host "Using $env:STOCK_PREDICTOR_PYTHON. Its packages are left to you (see requirements.txt)."
    } else {
        # PowerShell also runs on Linux and macOS, where the layout differs.
        $python = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
        if ($env:OS -ne 'Windows_NT') { $python = Join-Path $PSScriptRoot '.venv/bin/python' }

        if (-not (Test-Run $python @('-m', 'pip', '--version'))) {
            $check = 'import sys; sys.exit(sys.version_info < (3, 9))'
            $base = @('py', 'python', 'python3') |
                Where-Object { Test-Run $_ @('-c', $check) } | Select-Object -First 1
            if (-not $base) { Fail 'Python 3.9 or newer was not found. Install it from https://www.python.org' }
            Write-Host 'Creating the Python environment in .venv'
            & $base -m venv .venv
            if ($LASTEXITCODE -ne 0) { Fail 'Could not create .venv.' }
        }

        # A copy of the requirements marks what has been installed.
        $installed = '.venv/installed-requirements.txt'
        $wanted = Get-Content requirements.txt -Raw
        if (-not (Test-Path $installed) -or (Get-Content $installed -Raw) -ne $wanted) {
            Write-Host 'Installing Python packages'
            & $python -m pip install --disable-pip-version-check --quiet -r requirements.txt
            if ($LASTEXITCODE -ne 0) { Fail 'Could not install the Python packages.' }
            Copy-Item requirements.txt $installed
        }
    }

    Write-Host 'Building the app'
    cargo build --release --locked
    if ($LASTEXITCODE -ne 0) { Fail 'The build failed.' }

    # Put the program where it is easy to find. It needs the files in this folder to work.
    $built = 'target/release/stock-predictor.exe'
    $app = 'StockPredictor.exe'
    if (Test-Path $built) {
        if (-not (Test-Path $app) -or (Get-FileHash $app).Hash -ne (Get-FileHash $built).Hash) {
            try { Copy-Item $built $app } catch { Fail "Could not replace $app. Close the app and try again." }
        }
        Write-Host "Ready. Double-click $app or run .\run.ps1"
    } else {
        Write-Host 'Ready. Start the app with .\run.ps1'
    }
} finally {
    Pop-Location
}
