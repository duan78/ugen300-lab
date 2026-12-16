# restart_hailo.ps1 - restarts the Hailo USB service and the module's PnP device (elevated).
# Use when the module answers control transfers only intermittently.
$log = Join-Path $PSScriptRoot 'restart_hailo.out.txt'
Start-Transcript -Path $log -Force | Out-Null
Restart-Service hailo_usb_service -Force -ErrorAction Continue
Get-Service hailo_usb_service | Format-Table Name,Status -AutoSize
$ids = @(Get-PnpDevice -PresentOnly | Where-Object { $_.InstanceId -like 'USB\VID_0B05&PID_1D6F\*' } | ForEach-Object { $_.InstanceId })
foreach ($id in $ids) { pnputil /restart-device "$id"; "restart $id -> $LASTEXITCODE" }
Start-Sleep -Seconds 5
Stop-Transcript | Out-Null
