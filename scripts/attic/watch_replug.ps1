# watch_replug.ps1 - non-elevated watcher: waits for the module to appear on the bus,
# then launches the elevated bench sequence (the UAC prompt appears at that moment).
$PSArrival = {
    $d = Get-PnpDevice -PresentOnly | Where-Object { $_.InstanceId -match 'VID_0B05&PID_1D6F' } | Select-Object -First 1
    if ($d) { (Get-PnpDeviceProperty -InstanceId $d.InstanceId -KeyName DEVPKEY_Device_LastArrivalDate).Data.ToString('o') } else { 'GONE' }
}
$last = & powershell -NoProfile -Command $PSArrival
Write-Output "baseline: $last - waiting for a replug"
while ($true) {
    $now = & powershell -NoProfile -Command $PSArrival
    if ($now -ne 'GONE' -and $now -ne $last) { break }
    Start-Sleep -Seconds 3
}
Write-Output "replug detected: $now - launching elevated bench sequence"
Start-Process -Wait -Verb RunAs -FilePath 'powershell.exe' -ArgumentList @(
    '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', 'C:\Users\Arnaud\Desktop\ugen300\scripts\bench_when_ready.ps1'
)
Write-Output "elevated sequence finished"
