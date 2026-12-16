# provision_and_bench.ps1 - one elevated shot: re-provision the factory-state module,
# verify, then run the full bench (run_all.py does a USB bus reset between models).
$ErrorActionPreference = 'Continue'
$log = 'C:\Users\Arnaud\Desktop\ugen300\provision_and_bench.log'
Start-Transcript -Path $log -Force | Out-Null

$env:PATH = 'C:\Program Files\HailoRT\bin;' + $env:PATH
$fwDir  = 'C:\Program Files\HailoRT\driver\hailo10h_usb'
$target = Join-Path $fwDir 'hailo-update-image-hailo10-usb-dongle.swu'
$backup = 'C:\Users\Arnaud\Desktop\ugen300\_dl\hailo-update-image-hailo10-usb-dongle.ORIG_5.5.0.swu'
$asus   = 'C:\Users\Arnaud\Desktop\ugen300\_dl\UGen300_USB_FW_Upgrade\provisionV3\hailo-update-image-hailo10-usb-dongle.swu'

# wait for the device
for ($i = 0; $i -lt 30; $i++) {
    if (Get-PnpDevice -PresentOnly | Where-Object { $_.InstanceId -match 'VID_0B05&PID_1D6F' }) { break }
    Start-Sleep 2
}

try {
    Copy-Item $asus $target -Force
    "=== flashing ASUS provision image"
    & 'C:\Program Files\HailoRT\bin\hailo_usb_loader.exe' fw-update
    "flash exit: $LASTEXITCODE"
}
finally {
    Copy-Item $backup $target -Force
    "=== original image restored"
}

Start-Sleep -Seconds 15
"=== identify"
& 'C:\Program Files\HailoRT\bin\hailortcli.exe' fw-control identify

if (& 'C:\Program Files\HailoRT\bin\hailortcli.exe' fw-control identify 2>&1 | Select-String 'Firmware Version') {
    "=== firmware OK - launching full bench"
    Start-Sleep -Seconds 20
    Set-Location 'C:\Users\Arnaud\Desktop\ugen300\bench'
    & 'C:\Users\Arnaud\Desktop\ugen300\.venv\Scripts\python.exe' run_all.py
    "bench exit: $LASTEXITCODE"
} else {
    "=== firmware still incompatible - no bench"
}
Stop-Transcript | Out-Null
