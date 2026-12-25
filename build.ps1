# Prepare everything the app needs: Python packages in .venv, then the release build.
# Safe to run again at any time; finished steps are skipped.
# On Windows it also creates StockPredictor.exe. Add -Zip for a StockPredictor.zip to pass on.
# Kept to plain ASCII and Windows PowerShell 5.1 features.
param([switch]$Zip)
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

# A complete Python with the packages the app needs, so that others do not have to install any.
# Kept in target and only made again when the version or the requirements change.
function Get-PortablePython {
    $version = '3.13.17'
    $hash = 'DCE409744B088F94C6E37BA41F8100C384C27E029E843237364C602D30D475E5'
    $folder = Join-Path $PSScriptRoot "target/python-$version"
    $marker = "$folder/installed-requirements.txt"
    $wanted = Get-Content requirements.txt -Raw
    if ((Test-Path $marker) -and (Get-Content $marker -Raw) -eq $wanted) { return $folder }

    Write-Host "Downloading Python $version for the zip"
    if (Test-Path $folder) { Remove-Item $folder -Recurse -Force }
    $download = Join-Path $PSScriptRoot "target/python-$version.zip"
    $ProgressPreference = 'SilentlyContinue'   # the progress bar slows downloads down a lot
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    try {
        Invoke-WebRequest "https://api.nuget.org/v3-flatcontainer/python/$version/python.$version.nupkg" -OutFile $download -UseBasicParsing
    } catch { Fail "Could not download Python: $_" }
    if ((Get-FileHash $download -Algorithm SHA256).Hash -ne $hash) { Fail 'The downloaded Python is damaged. Try again.' }
    $unpacked = "$folder-unpacked"
    if (Test-Path $unpacked) { Remove-Item $unpacked -Recurse -Force }
    [IO.Compression.ZipFile]::ExtractToDirectory($download, $unpacked)
    Move-Item "$unpacked/tools" $folder
    Remove-Item $unpacked, $download -Recurse -Force

    Write-Host 'Installing its packages'
    & "$folder/python.exe" -I -m pip install --disable-pip-version-check --no-warn-script-location --no-compile --quiet -r requirements.txt | Out-Host
    if ($LASTEXITCODE -ne 0) { Fail 'Could not install the packages for the zip.' }
    # Only needed to develop with Python or pandas.
    foreach ($unused in 'include', 'libs', 'Lib/site-packages/pandas/tests') {
        if (Test-Path "$folder/$unused") { Remove-Item "$folder/$unused" -Recurse -Force }
    }
    Copy-Item requirements.txt $marker
    return $folder
}

# Zip the program with Python and everything else it needs, but without any data or trained models.
function New-Package($app) {
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $python = Get-PortablePython
    Write-Host 'Creating StockPredictor.zip'
    $folder = Join-Path $PSScriptRoot 'target/package/StockPredictor'
    if (Test-Path $folder) { Remove-Item $folder -Recurse -Force }
    New-Item $folder -ItemType Directory -Force | Out-Null
    Copy-Item $app, 'worker.py', 'requirements.txt', 'LICENSE' $folder
    Copy-Item 'assets/fonts/LICENSE.txt' "$folder/FONT LICENSE.txt"
    Copy-Item $python "$folder/python" -Recurse
    foreach ($package in 'core', 'data', 'ml', 'services', 'storage', 'strategies') {
        New-Item "$folder/$package" -ItemType Directory | Out-Null
        Copy-Item "$package/*.py" "$folder/$package"
    }
    @(
        'Stock Price Predictor'
        ''
        '1. Unzip this folder. The app does not work from inside the zip.'
        '2. Double-click StockPredictor.exe.'
        '3. Add a stock, for example AAPL.'
        ''
        'Nothing has to be installed. An internet connection is needed for prices.'
        'Keep the files together. The app saves its data in this folder.'
    ) | Set-Content "$folder/READ ME FIRST.txt"
    $archive = Join-Path $PSScriptRoot 'StockPredictor.zip'
    if (Test-Path $archive) { Remove-Item $archive }
    [IO.Compression.ZipFile]::CreateFromDirectory($folder, $archive, 'Optimal', $true)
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
        if ($Zip) {
            New-Package $app
        }
        Write-Host "Ready. Double-click $app or run .\run.ps1"
    } else {
        Write-Host 'Ready. Start the app with .\run.ps1'
    }
} finally {
    Pop-Location
}
