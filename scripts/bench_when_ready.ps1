# bench_when_ready.ps1 - waits for the module's return, checks/provisions the firmware,
# then runs the full bench. Elevated; launched by the non-elevated watcher.
$ErrorActionPreference = 'Continue'
$log = 'C:\Users\Arnaud\Desktop\ugen300\bench_when_ready.log'
Start-Transcript -Path $log -Force | Out-Null
$env:PATH = 'C:\Program Files\HailoRT\bin;' + $env:PATH

$fwDir  = 'C:\Program Files\HailoRT\driver\hailo10h_usb'
$target = Join-Path $fwDir 'hailo-update-image-hailo10-usb-dongle.swu'
$backup = 'C:\Users\Arnaud\Desktop\ugen300\_dl\hailo-update-image-hailo10-usb-dongle.ORIG_5.5.0.swu'
$asus   = 'C:\Users\Arnaud\Desktop\ugen300\_dl\UGen300_USB_FW_Upgrade\provisionV3\hailo-update-image-hailo10-usb-dongle.swu'

# wait for boot
Start-Sleep -Seconds 30
"=== identify after boot"
$ok = $false
& 'C:\Program Files\HailoRT\bin\hailortcli.exe' fw-control identify | Tee-Object -Variable idOut
if ($idOut | Select-String 'Firmware Version') { $ok = $true }

if (-not $ok) {
    "=== firmware incompatible - provisioning"
    try {
        Copy-Item $asus $target -Force
        & 'C:\Program Files\HailoRT\bin\hailo_usb_loader.exe' fw-update
        "flash exit: $LASTEXITCODE"
    }
    finally { Copy-Item $backup $target -Force }
    Start-Sleep -Seconds 40
    & 'C:\Program Files\HailoRT\bin\hailortcli.exe' fw-control identify | Tee-Object -Variable idOut2
    if ($idOut2 | Select-String 'Firmware Version') { $ok = $true }
}

if ($ok) {
    "=== firmware OK - launching full bench"
    Start-Sleep -Seconds 10
    Set-Location 'C:\Users\Arnaud\Desktop\ugen300\bench'
    & 'C:\Users\Arnaud\Desktop\ugen300\.venv\Scripts\python.exe' run_all.py
    "bench exit: $LASTEXITCODE"
} else {
    "=== firmware still not OK - no bench"
}
Stop-Transcript | Out-Null
