# Elevated: stop any previous elevated bench instance, then start the night bench.
Get-Process python -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" |
    Where-Object { $_.ProcessId -ne $PID -and $_.CommandLine -match 'night_bench|bench_when_ready|run_bench_elevated' } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
Start-Sleep 2
& 'C:\Users\Arnaud\Desktop\ugen300\scripts\night_bench.ps1'
