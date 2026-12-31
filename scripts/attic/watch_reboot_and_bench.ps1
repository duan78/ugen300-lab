# watch_reboot_and_bench.ps1 - non-elevated: waits for the module to re-appear after its
# post-flash reboot, then launches the elevated bench (one UAC at that moment).
$PSArrival = {
    $d = Get-PnpDevice -PresentOnly | Where-Object { $_.InstanceId -match 'VID_0B05&PID_1D6F' } | Select-Object -First 1
    if ($d) { (Get-PnpDeviceProperty -InstanceId $d.InstanceId -KeyName DEVPKEY_Device_LastArrivalDate).Data.ToString('o') } else { 'GONE' }
}
Write-Output "waiting for the module to come back after its reboot"
while ($true) {
    $now = & powershell -NoProfile -Command $PSArrival
    if ($now -ne 'GONE') { break }
    Start-Sleep -Seconds 3
}
Write-Output "module back: $now - settling 45s then launching bench"
Start-Sleep -Seconds 45
Start-Process -Wait -Verb RunAs -FilePath 'powershell.exe' -ArgumentList @(
    '-NoProfile', '-ExecutionPolicy', 'Bypass', '-Command',
    "Set-Location 'C:\Users\Arnaud\Desktop\ugen300\bench'; " +
    "Get-Process python -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue; " +
    "`$env:PATH = 'C:\Program Files\HailoRT\bin;' + `$env:PATH; " +
    "& 'C:\Users\Arnaud\Desktop\ugen300\.venv\Scripts\python.exe' run_all.py " +
    "> 'C:\Users\Arnaud\Desktop\ugen300\bench\run_full.log' 2>&1"
)
Write-Output "bench finished"
