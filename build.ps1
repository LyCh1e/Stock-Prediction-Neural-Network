# Prepare everything the app needs: Python packages in .venv, then the release build.
# Safe to run again at any time; finished steps are skipped.
# On Windows it also creates StockPredictor.exe, with Python inside. -SkipExe leaves that out.
# Kept to plain ASCII and Windows PowerShell 5.1 features.
param([switch]$SkipExe)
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

# A complete Python with the packages the app needs, to put inside the .exe.
# Kept in target and only made again when the version or the requirements change.
function Get-PortablePython {
    $version = '3.13.17'
    $hash = 'DCE409744B088F94C6E37BA41F8100C384C27E029E843237364C602D30D475E5'
    $folder = Join-Path $PSScriptRoot "target/python-$version"
    $marker = "$folder/installed-requirements.txt"
    $wanted = Get-Content requirements.txt -Raw
    if ((Test-Path $marker) -and (Get-Content $marker -Raw) -eq $wanted) { return $folder }

    Write-Host "Downloading Python $version to put inside the app"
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
    if ($LASTEXITCODE -ne 0) { Fail 'Could not install the packages to put inside the app.' }
    # Only needed to develop with Python or pandas, or to install more packages.
    foreach ($unused in 'include', 'libs', 'Lib/ensurepip', 'Lib/site-packages/pip', 'Lib/site-packages/pandas/tests') {
        if (Test-Path "$folder/$unused") { Remove-Item "$folder/$unused" -Recurse -Force }
    }
    Copy-Item requirements.txt $marker
    return $folder
}

# Copy the program and append an archive with Python and the worker, which it unpacks when needed.
function New-App($built, $app) {
    Add-Type -AssemblyName System.IO.Compression, System.IO.Compression.FileSystem
    $python = Get-PortablePython
    Write-Host "Creating $app"
    $files = @(Get-ChildItem $python -Recurse -File | Where-Object { $_.FullName -notmatch '__pycache__' } | ForEach-Object {
        @{ Path = $_.FullName; Name = 'python' + $_.FullName.Substring($python.Length) }
    })
    $files += @{ Path = Join-Path $PSScriptRoot 'worker.py'; Name = 'app/worker.py' }
    foreach ($package in 'core', 'data', 'ml', 'services', 'storage', 'strategies') {
        $files += @(Get-ChildItem "$package/*.py" | ForEach-Object { @{ Path = $_.FullName; Name = "app/$package/$($_.Name)" } })
    }

    $archive = Join-Path $PSScriptRoot 'target/python-part.zip'
    if (Test-Path $archive) { Remove-Item $archive }
    $zip = [IO.Compression.ZipFile]::Open($archive, 'Create')
    try {
        foreach ($file in $files) {
            # Windows PowerShell would write backslashes, which the zip format does not allow.
            $name = $file.Name.Replace('\', '/')
            [void][IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, $file.Path, $name, 'Optimal')
        }
    } finally { $zip.Dispose() }

    try { $output = [IO.File]::Create((Join-Path $PSScriptRoot $app)) }
    catch { Fail "Could not replace $app. Close the app and try again." }
    try {
        foreach ($part in (Join-Path $PSScriptRoot $built), $archive) {
            $source = [IO.File]::OpenRead($part)
            try { $source.CopyTo($output) } finally { $source.Dispose() }
        }
    } finally { $output.Dispose() }
    Remove-Item $archive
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

    # The .exe has everything inside and can be copied to other computers.
    $built = 'target/release/stock-predictor.exe'
    if ((Test-Path $built) -and -not $SkipExe) {
        New-App $built 'StockPredictor.exe'
        Write-Host 'Ready. Double-click StockPredictor.exe'
    } else {
        Write-Host 'Ready. Start the app with .\run.ps1'
    }
} finally {
    Pop-Location
}
