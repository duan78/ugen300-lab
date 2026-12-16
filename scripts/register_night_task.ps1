# Elevated: register a logon task that runs the night bench with highest privileges,
# so the bench starts by itself after a reboot, without any prompt.
$action  = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument '-NoProfile -ExecutionPolicy Bypass -WindowStyle Minimized -File "C:\Users\Arnaud\Desktop\ugen300\scripts\night_bench.ps1"'
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$set     = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Hours 12) -StartWhenAvailable
Register-ScheduledTask -TaskName 'UGen300NightBench' -Action $action -Trigger $trigger -Settings $set -RunLevel Highest -Force | Out-Null
# stop whatever is still fighting for the module
Get-Process python -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" |
    Where-Object { $_.ProcessId -ne $PID -and $_.CommandLine -match 'night_bench|kill_and_run' } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
(Get-ScheduledTask -TaskName 'UGen300NightBench').State
