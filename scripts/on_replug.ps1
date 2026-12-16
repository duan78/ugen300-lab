# on_replug.ps1 - waits for the module to be unplugged and plugged back in, rests, then
# runs the whole bench in one session and builds the report. Not elevated.
$root = 'C:\Users\Arnaud\Desktop\ugen300'
$bench = "$root\bench"
$env:PATH = 'C:\Program Files\HailoRT\bin;' + $env:PATH
function Get-Arrival {
    $d = Get-PnpDevice -PresentOnly | Where-Object { $_.InstanceId -match 'VID_0B05&PID_1D6F' } | Select-Object -First 1
    if ($d) { (Get-PnpDeviceProperty -InstanceId $d.InstanceId -KeyName DEVPKEY_Device_LastArrivalDate).Data.ToString('o') } else { 'GONE' }
}
$base = Get-Arrival
"waiting for a replug (baseline $base) $(Get-Date -Format 'HH:mm:ss')"
while ($true) {
    Start-Sleep 3
    $now = Get-Arrival
    if ($now -ne 'GONE' -and $now -ne $base) { break }
}
"replug detected ($now): resting 60 s"
Start-Sleep 60
Get-Process python -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Remove-Item "$bench\results\*.json" -ErrorAction SilentlyContinue
Set-Location $bench
"bench start $(Get-Date -Format 'HH:mm:ss')"
& cmd /c "`"$root\.venv\Scripts\python.exe`" bench_single_session.py > run_full.log 2>&1"
"bench end $(Get-Date -Format 'HH:mm:ss')"
& "$root\.venv\Scripts\python.exe" run_all.py --only report *> report_build.log
Get-Content "$bench\run_full.log" | Where-Object { $_ -notmatch 'HailoRT\] \[error\]|not ready|Traceback|File |\^\^' } | Select-Object -First 60
