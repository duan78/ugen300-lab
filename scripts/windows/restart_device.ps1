# restart_device.ps1 - restarts every present Hailo-10 USB device (must run elevated).
# The demos report that closing a HailoRT session can leave the UGen300 unresponsive on
# Windows; a PnP restart brings it back without unplugging. Exit code 0 = restarted all.
# 8-D06: the UGen300 ships with TWO USB product IDs (PID_1D6F and PID_17AB, different
# firmware revisions) — match both or the restart silently misses half the units.
$ErrorActionPreference = 'Continue'
$ids = @(Get-PnpDevice -PresentOnly | Where-Object {
            $_.InstanceId -like 'USB\VID_0B05&PID_1D6F\*' -or
            $_.InstanceId -like 'USB\VID_0B05&PID_17AB\*' } |
         ForEach-Object { $_.InstanceId })
if ($ids.Count -eq 0) { Write-Output 'NO_DEVICE'; exit 2 }
$code = 0
foreach ($id in $ids) {
    pnputil /restart-device "$id" | Out-Null
    if ($LASTEXITCODE -ne 0) { $code = $LASTEXITCODE }
    Write-Output "restart $id -> $LASTEXITCODE"
}
Start-Sleep -Seconds 4
exit $code
