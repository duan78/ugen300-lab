# Elevated: re-enumerate the module so hailo_usb_service reloads its firmware.
$d = Get-PnpDevice -PresentOnly | Where-Object { $_.InstanceId -match 'VID_0B05&PID_1D6F' } | Select-Object -First 1
if ($d) { pnputil /restart-device $d.InstanceId | Out-Null }
Start-Sleep 25
$n = Get-PnpDevice -PresentOnly | Where-Object { $_.InstanceId -match 'VID_0B05&PID_1D6F' } | Select-Object -First 1
"module: " + $(if ($n) { $n.InstanceId + ' status ' + $n.Status } else { 'GONE' })
