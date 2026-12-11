$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)

function Get-VerifiedFile($Url, $Path, $Algorithm, $Checksum) {
    if (-not (Test-Path -LiteralPath $Path)) {
        $partial = "$Path.partial"
        & curl.exe --fail --location --retry 3 --silent --show-error --output $partial $Url
        if ($LASTEXITCODE -ne 0) { throw "Download failed for $Url." }
        if ((Get-FileHash -LiteralPath $partial -Algorithm $Algorithm).Hash -ne $Checksum) {
            throw "Checksum mismatch for $partial."
        }
        Move-Item -LiteralPath $partial -Destination $Path
    } elseif ((Get-FileHash -LiteralPath $Path -Algorithm $Algorithm).Hash -ne $Checksum) {
        throw "Checksum mismatch for $Path."
    }
}

$python = '.\.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw 'Run scripts/setup.ps1 first.' }
New-Item -ItemType Directory -Force data\raw, data\weights | Out-Null
$archive = 'data\raw\FracAtlas.zip'
Get-VerifiedFile 'https://ndownloader.figshare.com/files/65518038' $archive MD5 'FE9DA2C7C285915EBEE69DFDAB8FD396'
if (-not (Test-Path -LiteralPath 'data\raw\FracAtlas\dataset.csv')) {
    if (Test-Path -LiteralPath 'data\raw\FracAtlas') { throw 'An incomplete extraction exists at data/raw/FracAtlas.' }
    $stage = 'data\raw\.extracting'
    & $python -m zipfile -e $archive $stage
    if ($LASTEXITCODE -ne 0) { throw 'FracAtlas extraction failed.' }
    Move-Item -LiteralPath "$stage\FracAtlas" -Destination 'data\raw\FracAtlas'
    Remove-Item -LiteralPath $stage
}
Write-Output 'Verified FracAtlas v7 archive. Extracted data are in data/raw/FracAtlas.'
Get-VerifiedFile 'https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth' 'data\weights\mobilenet_v3_small-047dcff4.pth' SHA256 '047DCFF4ADDEF86EA5BC2EFF13C9614DC11F47AB1160D0A71A25E7DB994F4E1F'
Write-Output 'Verified TorchVision MobileNetV3-Small weights.'
