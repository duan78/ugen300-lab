# Elevated: recover a wedged module without a replug by reflashing (deep restart), using the
# image hailo_usb_service currently loads, so the next power cycle yields the same firmware.
$sysdir = 'C:\Windows\System32\drivers\hailo\hailo10h_usb'
$target = 'C:\Program Files\HailoRT\driver\hailo10h_usb\hailo-update-image-hailo10-usb-dongle.swu'
$backup = 'C:\Users\Arnaud\Desktop\ugen300\_dl\hailo-update-image-hailo10-usb-dongle.ORIG_5.5.0.swu'
Get-Process python -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
try {
    Copy-Item (Join-Path $sysdir 'hailo-update-image-hailo10-usb-dongle.swu') $target -Force
    $out = (& 'C:\Program Files\HailoRT\bin\hailo_usb_loader.exe' fw-update 2>&1 | Out-String) -replace '\s+', ' '
} finally { Copy-Item $backup $target -Force }
"flash: " + $(if ($out -match 'completed successfully') { 'OK' } else { $out.Substring(0, [Math]::Min(200, $out.Length)) })
for ($i = 0; $i -lt 60; $i++) {
    $d = Get-PnpDevice -PresentOnly | Where-Object { $_.InstanceId -match 'VID_0B05&PID_1D6F' } | Select-Object -First 1
    if ($d) { $a = (Get-PnpDeviceProperty -InstanceId $d.InstanceId -KeyName DEVPKEY_Device_LastArrivalDate).Data; if (((Get-Date) - $a).TotalSeconds -gt 20) { break } }
    Start-Sleep 5
}
"module: " + $(if ($d) { $d.InstanceId + ' arrived ' + $a.ToString('HH:mm:ss') } else { 'GONE' })
