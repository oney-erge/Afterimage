# Log the GPU's dedicated and shared memory as Windows sees it, every 30 s, until a run
# finishes. Shared usage growing means VRAM spilled into system RAM (WDDM does this
# silently when GPU memory is oversubscribed); WSL cannot see it, Windows can.
# speclab.py status reads the CSV and flags a spill.
#
#   powershell -File scripts\speclab_gpumem.ps1 -Dir results\speclab\<run> [-Marker chain.done]
param([Parameter(Mandatory = $true)][string]$Dir, [string]$Marker = "chain.done",
      [double]$MaxHours = 14, [int]$Every = 30)
$csv = Join-Path $Dir "gpu_memory_windows.csv"
if (-not (Test-Path $csv)) { "time,dedicated_gb,shared_gb" | Out-File -FilePath $csv -Encoding ascii }
$deadline = (Get-Date).AddHours($MaxHours)
while ((Get-Date) -lt $deadline -and -not (Test-Path (Join-Path $Dir $Marker))) {
    try {
        $s = (Get-Counter -Counter "\GPU Adapter Memory(*)\Dedicated Usage",
              "\GPU Adapter Memory(*)\Shared Usage" -ErrorAction Stop).CounterSamples
        # the discrete GPU is the adapter with the most dedicated memory in use
        $ded = $s | Where-Object { $_.Path -like "*dedicated usage" } |
            Sort-Object CookedValue -Descending | Select-Object -First 1
        $luid = ($ded.Path -split "\(|\)")[1]
        $sh = $s | Where-Object { $_.Path -like "*$luid*shared usage" } | Select-Object -First 1
        "{0},{1:N3},{2:N3}" -f (Get-Date -Format s), ($ded.CookedValue / 1GB),
            ($sh.CookedValue / 1GB) | Out-File -FilePath $csv -Append -Encoding ascii
    } catch {}
    Start-Sleep -Seconds $Every
}
