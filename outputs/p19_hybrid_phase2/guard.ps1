# Run by run_phase2.sh every minute. After a GPU error a hybrid_v2 run can exit with one thread
# left in the graphics driver (2026-12-11, 13:25: still listed 20 minutes later); its launcher
# then never returns and the chain waits for ever. This finds such a run and stops its launcher
# (the .venv python.exe that started it), so the chain retries from the last save. A run has to
# be seen like that on two checks in a row before anything is stopped, and only a launcher whose
# command line is a hybrid_v2 script is ever stopped.
param([Parameter(Mandatory = $true)][string]$State)

$seen = @()
if (Test-Path $State) { $seen = @(Get-Content $State) }
$now = @()
foreach ($p in Get-CimInstance Win32_Process -Filter "Name='python.exe'") {
    if ($p.CommandLine -notmatch 'hybrid_v2_(train|eval)') { continue }
    $g = Get-Process -Id $p.ProcessId -ErrorAction SilentlyContinue
    if (-not $g -or -not $g.HasExited) { continue }
    $parent = Get-CimInstance Win32_Process -Filter "ProcessId=$($p.ParentProcessId)"
    if (-not $parent -or $parent.CommandLine -notmatch 'hybrid_v2_') { continue }
    $now += "$($p.ProcessId)"
    if ($seen -contains "$($p.ProcessId)") {
        taskkill /F /PID $parent.ProcessId | Out-Null
        "[{0}] guard: run {1} had exited but stayed listed; stopped its launcher {2}" -f `
            (Get-Date -Format 'MM-dd HH:mm'), $p.ProcessId, $parent.ProcessId
    }
}
Set-Content -Path $State -Value $now
