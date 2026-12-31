$taskFile = Join-Path $PSScriptRoot 'elevated_runner.ps1'
$action  = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$taskFile`""
$set     = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Hours 12) -StartWhenAvailable
Register-ScheduledTask -TaskName 'UGen300Runner' -Action $action -Settings $set -RunLevel Highest -Force | Out-Null
"registered: " + (Get-ScheduledTask -TaskName 'UGen300Runner').State
