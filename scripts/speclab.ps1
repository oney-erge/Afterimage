# Run speclab from Windows inside WSL, where the GPU Python environment lives.
#
#   .\scripts\speclab.ps1 --root poc --detach        # Phase 0 quick check (start here)
#   .\scripts\speclab.ps1 codesign results\speclab\<quick check>   # M26 co-design
#   .\scripts\speclab.ps1 live --corpus <corpus.json> --draft Qwen/Qwen3-0.6B --out <dir>
#   .\scripts\speclab.ps1 campaign --detach          # the whole two-stage paper run
#   .\scripts\speclab.ps1 status results\speclab\<campaign>
#   .\scripts\speclab.ps1 campaign --dry-run
#
# Arguments go to scripts/speclab.py unchanged (backslashes in relative paths are
# turned into slashes). The WSL interpreter defaults to the "afterimage" conda env;
# set SPECLAB_PYTHON to use another one.
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$python = $env:SPECLAB_PYTHON
if (-not $python) {
    # the default WSL user's conda env (also when the command itself runs as root)
    $wslHome = (& wsl.exe -- printenv HOME | Out-String).Trim()
    $python = "$wslHome/miniconda3/envs/afterimage/bin/python"
}
$user = @()
$rest = @($args)
if ($rest.Count -gt 0 -and $rest[0] -eq '--root') {
    # root inside WSL: needed only for cold-cache timing (drops the page cache)
    $user = @('-u', 'root')
    $rest = if ($rest.Count -gt 1) { $rest[1..($rest.Count - 1)] } else { @() }
}
$forward = @()
foreach ($a in $rest) { $forward += ([string]$a).Replace('\', '/') }
& wsl.exe @user --cd $repo -- $python scripts/speclab.py @forward
exit $LASTEXITCODE
