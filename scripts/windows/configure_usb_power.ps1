# configure_usb_power.ps1 - Disable USB 3 Link PM & Selective Suspend for UGen300 (Windows).
# Run in an elevated PowerShell prompt to prevent random USB disconnects / D3 wake hangs.

$ErrorActionPreference = 'Stop'

$USB_SUBGROUP = "2a737441-1930-4402-8d77-b2bebba308a3"
$USB_SELECTIVE_SUSPEND = "48e6b7a6-50f5-4782-a5d4-53bb8f07e226"
$USB3_LINK_PM = "d4e98f31-5ffe-4ce1-be31-1b38b384c009"

Write-Host "[ugen300] Disabling USB3 Link Power Management & Selective Suspend (AC + DC)..."
powercfg /setacvalueindex SCHEME_CURRENT $USB_SUBGROUP $USB3_LINK_PM 0
powercfg /setdcvalueindex SCHEME_CURRENT $USB_SUBGROUP $USB3_LINK_PM 0
powercfg /setacvalueindex SCHEME_CURRENT $USB_SUBGROUP $USB_SELECTIVE_SUSPEND 0
powercfg /setdcvalueindex SCHEME_CURRENT $USB_SUBGROUP $USB_SELECTIVE_SUSPEND 0
powercfg /setactive SCHEME_CURRENT

foreach ($devPid in @("1D6F", "17AB")) {
  $base = "HKLM:\SYSTEM\CurrentControlSet\Enum\USB\VID_0B05&PID_$devPid"
  if (Test-Path $base) {
    Get-ChildItem $base | ForEach-Object {
      $dp = Join-Path $_.PSPath "Device Parameters"
      if (Test-Path $dp) {
        Write-Host "[ugen300] Disabling device power management on $dp"
        New-ItemProperty -Path $dp -Name "EnhancedPowerManagementEnabled" -Value 0 -PropertyType DWord -Force | Out-Null
        New-ItemProperty -Path $dp -Name "SelectiveSuspendEnabled" -Value 0 -PropertyType DWord -Force | Out-Null
        New-ItemProperty -Path $dp -Name "AllowIdleIrpInD3" -Value 0 -PropertyType DWord -Force | Out-Null
      }
    }
  }
}

Write-Host "[ugen300] Done. Unplug/replug UGen300 or reboot if needed."
