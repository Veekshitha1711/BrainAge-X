# Keeps Windows awake while the demo run (generation + training) finishes, then runs
# calibration + evaluation. The sleep block is released automatically when this script exits.
$sig = '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
$k = Add-Type -MemberDefinition $sig -Name Power -Namespace Win32 -PassThru
$ES_CONTINUOUS = [uint32]2147483648; $ES_SYSTEM_REQUIRED = [uint32]1
[void]$k::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED)

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
function Busy {
  @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -match 'make_synthetic_data|scripts/train.py' }).Count -gt 0
}
while (Busy) { Start-Sleep -Seconds 60 }
"[$(Get-Date)] generation + training finished; running calibration and evaluation"
python -u scripts/fit_and_evaluate.py --config configs/demo_cpu.yaml
"[$(Get-Date)] exit code $LASTEXITCODE"
[void]$k::SetThreadExecutionState($ES_CONTINUOUS)
