$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)

$venvPython = '.\.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $venvPython)) {
    $basePython = $null
    if (Get-Command py.exe -ErrorAction SilentlyContinue) {
        try {
            $candidate = & py.exe -3.11 -c 'import sys; print(sys.executable)' 2>$null
            if ($LASTEXITCODE -eq 0) { $basePython = $candidate }
        } catch {
            # The launcher can exist before any Python runtime is registered.
            $basePython = $null
        }
    }

    if (-not $basePython) {
        $candidates = @(
            (Join-Path $env:USERPROFILE 'AppData\Local\Programs\Python\Python311\python.exe')
            (Join-Path (Get-Location) '.python311\python.exe')
            (Join-Path $env:USERPROFILE 'miniconda3\python.exe')
        )
        if ($env:CONDA_PREFIX) { $candidates += Join-Path $env:CONDA_PREFIX 'python.exe' }
        $condaEnvs = Join-Path $env:USERPROFILE 'miniconda3\envs'
        if (Test-Path -LiteralPath $condaEnvs) {
            $candidates += @(Get-ChildItem -LiteralPath $condaEnvs -Directory |
                ForEach-Object { Join-Path $_.FullName 'python.exe' })
        }
        $candidates += @(Get-Command python.exe -All -ErrorAction SilentlyContinue |
            Where-Object { $_.Source -notmatch '\\WindowsApps\\' } |
            Select-Object -ExpandProperty Source)
        foreach ($candidate in $candidates) {
            if (-not (Test-Path -LiteralPath $candidate)) { continue }
            & $candidate -c 'import sys; sys.exit(sys.version_info[:2] != (3, 11))'
            if ($LASTEXITCODE -eq 0) {
                $basePython = $candidate
                break
            }
        }
    }

    if (-not $basePython) {
        New-Item -ItemType Directory -Force data/installers | Out-Null
        $installer = Join-Path (Get-Location) 'data\installers\python-3.11.9-amd64.exe'
        & curl.exe --fail --location --retry 3 --silent --show-error --output $installer https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe
        if ($LASTEXITCODE -ne 0) { throw 'Python installer download failed.' }
        if ((Get-FileHash -LiteralPath $installer -Algorithm MD5).Hash -ne 'E8DCD502E34932EEBCAF1BE056D5CBCD') {
            throw 'Python installer checksum mismatch.'
        }
        $installPath = Join-Path (Get-Location) '.python311'
        $install = Start-Process -FilePath $installer -ArgumentList @('/quiet', 'InstallAllUsers=0',
            'Include_launcher=0', 'Include_pip=1', 'Include_test=0', 'PrependPath=0',
            "TargetDir=`"$installPath`"") -WindowStyle Hidden -Wait -PassThru
        if ($install.ExitCode -ne 0) { throw "Python installation exited with $($install.ExitCode)." }
        $basePython = Join-Path $installPath 'python.exe'
    }

    & $basePython -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Virtual environment creation failed.' }
}

& $venvPython -c 'import sys; assert sys.version_info[:2] == (3, 11); print(sys.version)'
if ($LASTEXITCODE -ne 0) { throw 'The existing .venv must use Python 3.11.' }
& $venvPython -m pip --disable-pip-version-check install --index-url https://download.pytorch.org/whl/cpu 'torch==2.10.0+cpu' 'torchvision==0.25.0+cpu'
if ($LASTEXITCODE -ne 0) { throw 'CPU PyTorch installation failed.' }
& $venvPython -m pip --disable-pip-version-check install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Image dependency installation failed.' }
& $venvPython -m pip check
if ($LASTEXITCODE -ne 0) { throw 'The environment contains incompatible dependencies.' }
& $venvPython -m fracture.check_env
if ($LASTEXITCODE -ne 0) { throw 'Environment import check failed.' }
