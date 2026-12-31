# Elevated runner: executes the command stored in elevated\CMD.txt, writes output to
# elevated\OUT.txt, then clears the command. Lets the session drive elevated steps
# (device restarts, service control, flashes) through the registered task, no prompts.
$root = Split-Path -Parent $PSScriptRoot   # <repo>\scripts -> <repo>
Set-Location (Join-Path $root 'elevated')
if (Test-Path 'CMD.txt') {
    $cmd = Get-Content 'CMD.txt' -Raw
    Remove-Item 'CMD.txt' -Force
    "=== start $(Get-Date -Format 'HH:mm:ss')" | Set-Content 'OUT.txt'
    cmd /c "$cmd" >> 'OUT.txt' 2>&1
    "=== exit $LASTEXITCODE $(Get-Date -Format 'HH:mm:ss')" | Add-Content 'OUT.txt'
}
