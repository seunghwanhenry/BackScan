# BackScan v6 experiments on one GPU with six worker processes (PowerShell, from the folder with data\ and results_v5\).
#   powershell -ExecutionPolicy Bypass -File .\launch_v6.ps1
# Re-running is safe: finished runs are skipped. Logs go to logs_v6\.
$ErrorActionPreference = "Stop"
$N = 6
New-Item -ItemType Directory -Force -Path logs_v6 | Out-Null
$env:MWM_QUICK = "0"

# 1) one process: check and repair the results folder, numerical checks of the new variants
$env:MWM_N_WORKERS = "1"; $env:MWM_WORKER = "0"; $env:MWM_PHASES6 = "repair"
python run_v6.py *> logs_v6\v6_repair.log
Get-Content logs_v6\v6_repair.log | Select-String "v6 check|repair"

# 2) six workers: training phases
$procs = @()
for ($k = 0; $k -lt $N; $k++) {
    $env:MWM_N_WORKERS = "$N"; $env:MWM_WORKER = "$k"; $env:MWM_PHASES6 = "e1,e2,e3,e5"
    $procs += Start-Process -FilePath python -ArgumentList "run_v6.py" -PassThru -WindowStyle Minimized `
        -RedirectStandardOutput "logs_v6\v6_w$k.log" -RedirectStandardError "logs_v6\v6_w$k.err"
}
Write-Host "started $N workers: $($procs.Id -join ', ')  (progress: Get-Content logs_v6\v6_w0.log -Tail 5)"
$procs | Wait-Process

# 3) one process: locality and truncation checks from the saved checkpoints
$env:MWM_N_WORKERS = "1"; $env:MWM_WORKER = "0"; $env:MWM_PHASES6 = "locality,analysis"
python run_v6.py *> logs_v6\v6_locality.log
Write-Host "v6 finished. Send results_v5\tables, results_v5\runs*.csv and logs_v6 (or tell Claude to look)."
