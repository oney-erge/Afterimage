# Stage the paper inputs on CPU by default. Only -Execute may start model measurements.
[CmdletBinding()]
param([switch]$Execute, [switch]$M30)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$homeWsl = (& wsl.exe -- printenv HOME | Out-String).Trim()
if ($LASTEXITCODE -ne 0 -or $homeWsl -notmatch '^/home/[^/]+$') { throw 'Cannot resolve the WSL research account.' }
$python = "$homeWsl/miniconda3/envs/afterimage/bin/python"
$guard = Join-Path $env:USERPROFILE '.gpu_guard'
$guardWsl = (& wsl.exe -- wslpath -u ($guard.Replace('\','/')) | Out-String).Trim()
if ($LASTEXITCODE -ne 0 -or -not $guardWsl) { throw 'Cannot resolve guard path.' }
$flags = @()
if ($M30) { $flags += '--m30' }
$holds = @()
foreach ($marker in 'STOP','PAUSE') {
    $path = Join-Path $guard $marker
    if (Test-Path -LiteralPath $path) { $holds += "$path $(Get-Content -LiteralPath $path -Raw)" }
}
if (-not $Execute) {
    & wsl.exe --cd $repo -- env CUDA_VISIBLE_DEVICES=-1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 $python scripts/speclab.py m27 @flags
    $status = $LASTEXITCODE
    if ($holds.Count) { Write-Warning "GPU launch on hold. $holds" }
    exit $status
}
if ($holds.Count) { throw "GPU launch on hold. $holds" }
if (-not (Test-Path -LiteralPath (Join-Path $guard 'policy.json'))) { throw 'Missing guard policy.' }
if (Get-ChildItem -LiteralPath (Join-Path $guard 'jobs') -Filter '*.json' -File) {
    throw 'Another guarded job is registered. Let it finish before starting M27.'
}
$flags += '--execute'
$envArgs = @('GPU_SAFETY=1',"GPU_GUARD_DIR=$guardWsl","HF_HOME=$homeWsl/.cache/huggingface",
    "AFTERIMAGE_CAMPAIGN=$homeWsl/afterimage_campaign",'HF_HUB_OFFLINE=1','PYTHONDONTWRITEBYTECODE=1',
    'PYTHONUNBUFFERED=1','PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True')
$log = Join-Path $repo 'results/speclab/m27-confirmation/session.log'
$signature = '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
$power = Add-Type -MemberDefinition $signature -Name ResearchSession -Namespace M27 -PassThru
try {
    [void]$power::SetThreadExecutionState(2147483649)
    # Windows PowerShell 5.1 turns every stderr line of a native program into an error
    # record, and 'Stop' makes the first one fatal (the GPU-safety notice is such a line).
    # Log stderr as text and judge the run by its exit code alone.
    $ErrorActionPreference = 'Continue'
    & wsl.exe -u root --cd $repo -- prlimit --nofile=1048576:1048576 env @envArgs $python scripts/speclab.py m27 @flags 2>&1 |
        ForEach-Object { "$_" } | Tee-Object -FilePath $log -Append
    $status = $LASTEXITCODE
} finally {
    $ErrorActionPreference = 'Stop'
    [void]$power::SetThreadExecutionState(2147483648)
}
exit $status
