# Example: .\scripts\run.ps1 cifar10 --set alpha=0.5 --check
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    $python = (Get-Command python -CommandType Application | Select-Object -First 1).Source
}
$dataset = "smoke"
$other = @()
if ($args.Count -gt 0) {
    $dataset = $args[0]
    $other = @($args | Select-Object -Skip 1)
}
if ($dataset -notin @("smoke","mnist","fashion_mnist","cifar10","cifar100")) {
    throw "Expected smoke, mnist, fashion_mnist, cifar10 or cifar100."
}
Push-Location -LiteralPath $root
try {
    & $python "main.py" --config "configs/$dataset.yaml" @other
    $status = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $status
