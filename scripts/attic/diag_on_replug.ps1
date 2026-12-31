# diag_on_replug.ps1 - waits for a replug, then runs the VENDOR tools only (no Python):
# identify, then hailortcli benchmark on two models. Tells whether the module survives
# continuous inference when driven by Hailo's own CLI.
$root = 'C:\Users\Arnaud\Desktop\ugen300'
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
"--- identify  $(Get-Date -Format 'HH:mm:ss')"
hailortcli fw-control identify 2>&1 | Where-Object { $_ -notmatch '\[error\]' }
"--- device after identify: $(Get-Arrival)"
foreach ($m in 'yolov8s', 'arcface_mobilefacenet') {
    "--- benchmark $m (5 s per mode)  $(Get-Date -Format 'HH:mm:ss')"
    hailortcli benchmark "$root\models\vision\$m.hef" -t 5 2>&1 | Where-Object { $_ -notmatch '\[error\]' } | Select-Object -Last 25
    "--- device after $m : $(Get-Arrival)  $(Get-Date -Format 'HH:mm:ss')"
}
"--- done"
