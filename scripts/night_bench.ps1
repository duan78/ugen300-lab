# night_bench.ps1 - elevated, unattended supervisor. NEVER calls hailortcli (its clean
# session close wedges the module). One model per bench process; between models the
# firmware is flashed again, which reboots the module from any state (even wedged).
$ErrorActionPreference = 'Continue'
$log = 'C:\Users\Arnaud\Desktop\ugen300\night_bench.log'
Start-Transcript -Path $log -Force | Out-Null
$py = 'C:\Users\Arnaud\Desktop\ugen300\.venv\Scripts\python.exe'
$bench = 'C:\Users\Arnaud\Desktop\ugen300\bench'
$logs  = 'C:\Users\Arnaud\Desktop\ugen300\bench\logs'
$target = 'C:\Program Files\HailoRT\driver\hailo10h_usb\hailo-update-image-hailo10-usb-dongle.swu'
$backup = 'C:\Users\Arnaud\Desktop\ugen300\_dl\hailo-update-image-hailo10-usb-dongle.ORIG_5.5.0.swu'
$asus   = 'C:\Users\Arnaud\Desktop\ugen300\_dl\UGen300_USB_FW_Upgrade\provisionV3\hailo-update-image-hailo10-usb-dongle.swu'
$settleSeconds = 180
if ($env:UGEN_SETTLE) { $settleSeconds = [int]$env:UGEN_SETTLE }
New-Item -ItemType Directory -Force -Path $logs | Out-Null

function Test-Module { [bool](Get-PnpDevice -PresentOnly | Where-Object { $_.InstanceId -match 'VID_0B05&PID_1D6F' }) }
function Wait-Module([int]$seconds) {
    for ($i = 0; $i -lt ($seconds / 5); $i++) { if (Test-Module) { return $true }; Start-Sleep 5 }
    return $false
}
function Get-Arrival {
    $d = Get-PnpDevice -PresentOnly | Where-Object { $_.InstanceId -match 'VID_0B05&PID_1D6F' } | Select-Object -First 1
    if ($d) { (Get-PnpDeviceProperty -InstanceId $d.InstanceId -KeyName DEVPKEY_Device_LastArrivalDate).Data } else { $null }
}
function Wait-Stable([int]$seconds) {
    # present, and present for at least 20 s (not in the middle of a re-enumeration)
    for ($i = 0; $i -lt ($seconds / 5); $i++) {
        $a = Get-Arrival
        if ($a -and ((Get-Date) - $a).TotalSeconds -gt 20) { return $true }
        Start-Sleep 5
    }
    return $false
}
function Reset-Module {
    Get-Process python -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    Start-Sleep 3
    Get-Process python -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    $n = @(Get-Process python -ErrorAction SilentlyContinue).Count
    if ($n -gt 0) { Write-Host "reset: $n python process(es) could not be stopped" }
    if (-not (Wait-Stable 7200)) { return $false }
    if (Test-Path 'C:\Users\Arnaud\Desktop\ugen300\NOFLASH') {
        Write-Host "reset: NOFLASH set - no flash, using the module as it is (settling $settleSeconds s)"
    } else {
        $done = $false
        for ($try = 1; $try -le 3 -and -not $done; $try++) {
            try {
                Copy-Item $asus $target -Force
                $out = (& 'C:\Program Files\HailoRT\bin\hailo_usb_loader.exe' fw-update 2>&1 | Out-String) -replace '\s+', ' '
            } finally { Copy-Item $backup $target -Force }
            $done = $out -match 'completed successfully'
            Write-Host ("reset: flash try $try => " + $(if ($done) { 'OK' } else { 'FAILED: ' + $out.Substring(0, [Math]::Min(160, $out.Length)) }))
            if (-not $done) { Start-Sleep 60; if (-not (Wait-Stable 900)) { return $false } }
        }
        if (-not $done) { Write-Host "reset: flash failed 3 times"; return $false }
        if (-not (Wait-Stable 900)) { return $false }
    }
    Write-Host "reset: module ready $(Get-Date -Format 'HH:mm:ss') as $((Get-PnpDevice -PresentOnly | Where-Object { $_.InstanceId -match 'VID_0B05&PID_1D6F' } | Select-Object -First 1).InstanceId), settling $settleSeconds s"
    Start-Sleep $settleSeconds
    return $true
}
function Bench-One([string]$kind, [string]$name) {
    $stem = [IO.Path]::GetFileNameWithoutExtension($name)
    Remove-Item "$bench\results\*_*.json" -ErrorAction SilentlyContinue
    Remove-Item "$bench\results\$kind.json" -ErrorAction SilentlyContinue
    Set-Location $bench
    & cmd /c "$py bench_single_session.py --only $kind --model $name > run_one.log 2>&1"
    Copy-Item "$bench\run_one.log" "$logs\$stem.log" -Force
    Get-Content "$bench\run_one.log" | Where-Object { $_ -notmatch 'HailoRT\] \[error\]|not ready' } | Select-Object -First 25 | ForEach-Object { Write-Host "    | $_" }
    $f = Get-ChildItem "$bench\results" -Filter "*_$stem.json" -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $f) { return $false }
    $j = Get-Content $f.FullName -Raw | ConvertFrom-Json
    return [bool]($j[0].status -eq 'ok')
}

if (Test-Path 'C:\Users\Arnaud\Desktop\ugen300\SERVICE') {
    # Documented ASUS setup (Windows form of their steps 4 and 7-10): the ASUS provision
    # image goes into the system firmware folder, hailo_usb_service (which loads the
    # firmware into the USB module at every connection) is enabled, and the module is
    # re-enumerated so the service loads it. Then the whole bench in one session.
    $sysdir = 'C:\Windows\System32\drivers\hailo\hailo10h_usb'
    $sysswu = Join-Path $sysdir 'hailo-update-image-hailo10-usb-dongle.swu'
    New-Item -ItemType Directory -Force -Path $sysdir | Out-Null
    if (-not (Test-Path (Join-Path $sysdir 'hailo-update-image-hailo10-usb-dongle.ORIG_5.5.0.swu'))) {
        Copy-Item $sysswu (Join-Path $sysdir 'hailo-update-image-hailo10-usb-dongle.ORIG_5.5.0.swu')
    }
    Copy-Item $asus $sysswu -Force
    Write-Host "=== system firmware image is now the ASUS provision image: $((Get-Item $sysswu).Length) bytes"
    Set-Service hailo_usb_service -StartupType Automatic
    Stop-Service hailo_usb_service -Force -ErrorAction SilentlyContinue
    Start-Sleep 2
    Start-Service hailo_usb_service
    Write-Host "=== hailo_usb_service: $((Get-Service hailo_usb_service).Status)"
    Get-Process python -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    foreach ($try in 1..3) {
        $d = Get-PnpDevice -PresentOnly | Where-Object { $_.InstanceId -match 'VID_0B05&PID_1D6F' } | Select-Object -First 1
        if ($d) { pnputil /restart-device $d.InstanceId | Out-Null }
        Start-Sleep 20
        $a = Get-Arrival
        if ($a -and ((Get-Date) - $a).TotalSeconds -lt 15) { break }
    }
    $id = (Get-PnpDevice -PresentOnly | Where-Object { $_.InstanceId -match 'VID_0B05&PID_1D6F' } | Select-Object -First 1).InstanceId
    Write-Host "=== module re-enumerated as $id - settling 90 s  $(Get-Date -Format 'HH:mm:ss')"
    Start-Sleep 90
    Remove-Item "$bench\results\*.json" -ErrorAction SilentlyContinue
    Set-Location $bench
    Write-Host "=== bench: all models in one session  $(Get-Date -Format 'HH:mm:ss')"
    & cmd /c "$py bench_single_session.py > run_full.log 2>&1"
    Copy-Item "$bench\run_full.log" "$logs\single_session.log" -Force
    Get-Content "$bench\run_full.log" | Where-Object { $_ -notmatch 'HailoRT\] \[error\]|not ready' } | Select-Object -First 80 | ForEach-Object { Write-Host "    | $_" }
    & $py run_all.py --only report *> report_build.log
    Write-Host "=== done  $(Get-Date -Format 'HH:mm:ss')"
    Stop-Transcript | Out-Null
    exit 0
}

"=== supervisor started $(Get-Date -Format 'HH:mm:ss') (settle $settleSeconds s)"

if ((Test-Path 'C:\Users\Arnaud\Desktop\ugen300\NOFLASH') -and (Test-Path 'C:\Users\Arnaud\Desktop\ugen300\SINGLE')) {
    # Test mode: wait for a physical replug (arrival time changes), rest, then run every
    # model in ONE session on the power-cycled module, without any flash.
    $base = Get-Arrival
    Write-Host "=== SINGLE/NOFLASH: waiting for a replug (baseline arrival $base) $(Get-Date -Format 'HH:mm:ss')"
    while ($true) {
        Start-Sleep 5
        $a = Get-Arrival
        if ($a -and $a -ne $base) { break }
    }
    Write-Host "=== replug detected ($a): settling $settleSeconds s"
    Start-Sleep $settleSeconds
    if (-not (Test-Module)) { Write-Host "=== module gone before the bench"; Stop-Transcript | Out-Null; exit 1 }
    Get-Process python -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    Remove-Item "$bench\results\*.json" -ErrorAction SilentlyContinue
    Set-Location $bench
    Write-Host "=== bench: all models in one session, no flash  $(Get-Date -Format 'HH:mm:ss')"
    & cmd /c "$py bench_single_session.py > run_full.log 2>&1"
    Copy-Item "$bench\run_full.log" "$logs\single_session.log" -Force
    Get-Content "$bench\run_full.log" | Where-Object { $_ -notmatch 'HailoRT\] \[error\]|not ready' } | Select-Object -First 80 | ForEach-Object { Write-Host "    | $_" }
    & $py run_all.py --only report *> report_build.log
    Write-Host "=== done  $(Get-Date -Format 'HH:mm:ss')"
    Stop-Transcript | Out-Null
    exit 0
}
$plan = & cmd /c "$py -c `"import sys; sys.path.insert(0, r'$bench'); from pathlib import Path; M = Path(r'C:\Users\Arnaud\Desktop\ugen300\models'); kinds = [('vision', M / 'vision', lambda n: True), ('stt', M / 'genai', lambda n: 'whisper' in n), ('vlm', M / 'genai', lambda n: '-vl' in n), ('llm', M / 'genai', lambda n: '-vl' not in n and 'whisper' not in n)]; [print(k + ' ' + p.name) for k, d, f in kinds for p in sorted(d.glob('*.hef')) if f(p.stem.lower())]`""
"=== $($plan.Count) models planned"
$results = @()
$failures = 0
foreach ($line in $plan) {
    $kind, $name = $line -split ' ', 2
    "=== [$($results.Count + 1)/$($plan.Count)] $kind $name  $(Get-Date -Format 'HH:mm:ss')"
    if (-not (Reset-Module)) { "=== module did not come back - waiting for a replug"; if (-not (Wait-Module 1800)) { "=== gave up waiting"; break }; Start-Sleep $settleSeconds }
    $t0 = Get-Date
    $ok = Bench-One $kind $name
    $verdict = $(if ($ok) { 'OK' } else { 'FAILED' }); if (-not $ok) { $failures++ }
    $results += "$kind $name => $verdict (" + [int]((Get-Date) - $t0).TotalSeconds + "s)"
    "=== result: " + $results[-1]
    if ($failures -ge 4 -and $results.Count -eq $failures) { "=== first $($results.Count) models all failed - stopping instead of burning the night"; break }
}
"=== SUMMARY"
$results
Set-Location $bench
& $py run_all.py --only report *> report_build.log
"=== report built: $(Test-Path 'results\REPORT.md')"
Stop-Transcript | Out-Null
