# Elevated: choose which image hailo_usb_service loads at connection (ASUS = provision image,
# anything else = original HailoRT 5.5.0 image), then re-enumerate the module.
param([string]$Which = 'ORIG')
$sysdir = 'C:\Windows\System32\drivers\hailo\hailo10h_usb'
$target = Join-Path $sysdir 'hailo-update-image-hailo10-usb-dongle.swu'
if ($Which -eq 'ASUS') {
    Copy-Item 'C:\Users\Arnaud\Desktop\ugen300\_dl\UGen300_USB_FW_Upgrade\provisionV3\hailo-update-image-hailo10-usb-dongle.swu' $target -Force
} else {
    Copy-Item (Join-Path $sysdir 'hailo-update-image-hailo10-usb-dongle.ORIG_5.5.0.swu') $target -Force
}
"system image: $Which -> $((Get-Item $target).Length) bytes"
$d = Get-PnpDevice -PresentOnly | Where-Object { $_.InstanceId -match 'VID_0B05&PID_1D6F' } | Select-Object -First 1
if ($d) { pnputil /restart-device $d.InstanceId | Out-Null }
Start-Sleep 25
$n = Get-PnpDevice -PresentOnly | Where-Object { $_.InstanceId -match 'VID_0B05&PID_1D6F' } | Select-Object -First 1
"module: " + $(if ($n) { $n.InstanceId + ' status ' + $n.Status } else { 'GONE' })
