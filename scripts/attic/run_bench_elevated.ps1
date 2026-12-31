# run_bench_elevated.ps1 - launches the full bench elevated so run_all.py can PNP-reset
# the module between models. One UAC prompt. The inner powershell does the redirection
# (Start-Process -Verb RunAs cannot take -RedirectStandardOutput).
Start-Process -Wait -Verb RunAs -FilePath "powershell.exe" -ArgumentList @(
    '-NoProfile', '-ExecutionPolicy', 'Bypass', '-Command',
    "Set-Location 'C:\Users\Arnaud\Desktop\ugen300\bench'; " +
    "`$env:PATH = 'C:\Program Files\HailoRT\bin;' + `$env:PATH; " +
    "& 'C:\Users\Arnaud\Desktop\ugen300\.venv\Scripts\python.exe' run_all.py " +
    "> 'C:\Users\Arnaud\Desktop\ugen300\bench\run_full.log' 2>&1"
)
