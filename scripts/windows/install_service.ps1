# install_service.ps1 - Install/remove the UGen300 HTTP server as a SYSTEM AtStartup task (P3).
#
# Uses Windows Task Scheduler (AtStartup, NT AUTHORITY\SYSTEM, RunLevel Highest, unlimited
# ExecutionTimeLimit, auto-restart on failure) rather than raw `sc.exe`: a Python console
# process does not implement Win32 StartServiceCtrlDispatcher and fails with SCM error 1053
# under sc.exe without a third-party wrapper (NSSM/WinSW).
#
# Running as SYSTEM also lets scripts/serve_supervised.py invoke scripts/windows/restart_device.ps1
# without interactive UAC prompts (unlocking V7 option b once approved by the user).
#
# Secrets: never written into the task XML or command line. If -ApiKeyEnv is set (default:
# UGEN_API_KEY) and exists in Machine environment variables, the launcher loads it at runtime
# and ugen300.server reads it from the environment.
#
# Usage (dry-run works WITHOUT elevation):
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\install_service.ps1 -DryRun
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\install_service.ps1 -Status
#   # Run in an elevated PowerShell prompt after explicit user approval:
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\install_service.ps1 -Model Llama3.2-1B-Instruct
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\install_service.ps1 -Uninstall

[CmdletBinding()]
param(
    [string]$RepoRoot = '',
    [string]$TaskName = 'UGen300Server',
    [string]$Model = 'Llama3.2-1B-Instruct',
    [string]$HostAddr = '127.0.0.1',
    [int]$Port = 8470,
    [string]$KvDir = '',
    [string]$SttBackend = '',
    [string]$ApiKeyEnv = 'UGEN_API_KEY',
    [switch]$NoSupervisor,
    [switch]$NoStart,
    [switch]$Uninstall,
    [switch]$Status,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'

if (-not $RepoRoot) {
    $RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
}
$RepoRoot = (Resolve-Path -LiteralPath $RepoRoot).Path
$PyExe = Join-Path $RepoRoot '.venv\Scripts\python.exe'
$SupervisorScript = Join-Path $RepoRoot 'scripts\serve_supervised.py'
if (-not $KvDir) {
    $KvDir = Join-Path $RepoRoot '_tmp\kv_cache'
}
$ServiceDir = Join-Path $RepoRoot '_tmp\service'
$LauncherPath = Join-Path $ServiceDir 'launch_ugen300_service.ps1'
$LogPath = Join-Path $RepoRoot 'notes\logs\ugen300-service.log'

function Test-IsAdmin {
    $id = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = New-Object Security.Principal.WindowsPrincipal($id)
    return $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

function Quote-PSLiteral([string]$s) {
    return "'" + ($s -replace "'", "''") + "'"
}

if ($Status) {
    $existing = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    if (-not $existing) {
        Write-Output "[ugen300] task '$TaskName': NOT INSTALLED"
        exit 0
    }
    $info = Get-ScheduledTaskInfo -TaskName $TaskName -ErrorAction SilentlyContinue
    Write-Output "[ugen300] task '$TaskName': State=$($existing.State) User=$($existing.Principal.UserId) RunLevel=$($existing.Principal.RunLevel)"
    if ($info) {
        Write-Output "[ugen300] LastRunTime=$($info.LastRunTime) LastTaskResult=$($info.LastTaskResult) NextRunTime=$($info.NextRunTime)"
    }
    exit 0
}

if ($Uninstall) {
    if ($DryRun) {
        Write-Output "[dry-run] Would stop and unregister scheduled task '$TaskName'"
        Write-Output "[dry-run] Would remove launcher '$LauncherPath'"
        exit 0
    }
    if (-not (Test-IsAdmin)) {
        Write-Error "[ugen300] -Uninstall requires an elevated PowerShell prompt (Run as Administrator)."
        exit 1
    }
    $existing = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    if ($existing) {
        Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
        Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
        Write-Output "[ugen300] Unregistered scheduled task '$TaskName'."
    } else {
        Write-Output "[ugen300] Task '$TaskName' is not registered."
    }
    if (Test-Path -LiteralPath $LauncherPath) {
        Remove-Item -LiteralPath $LauncherPath -Force
        Write-Output "[ugen300] Removed launcher '$LauncherPath'."
    }
    exit 0
}

# --- Install / DryRun validation ---
if (-not (Test-Path -LiteralPath $PyExe)) {
    Write-Error "[ugen300] Python venv not found: $PyExe"
    exit 1
}
if (-not $NoSupervisor -and -not (Test-Path -LiteralPath $SupervisorScript)) {
    Write-Error "[ugen300] Supervisor wrapper not found: $SupervisorScript"
    exit 1
}
if ($Port -lt 1 -or $Port -gt 65535) {
    Write-Error "[ugen300] Invalid -Port $Port (must be 1..65535)."
    exit 1
}

$serverArgs = @()
if (-not $NoSupervisor) {
    $serverArgs += $SupervisorScript
} else {
    $serverArgs += @('-m', 'ugen300.server')
}
$serverArgs += @('--model', $Model, '--host', $HostAddr, '--port', "$Port", '--kv-dir', $KvDir)
if ($SttBackend) {
    $serverArgs += @('--stt-backend', $SttBackend)
}

$argListLiteral = ($serverArgs | ForEach-Object { Quote-PSLiteral $_ }) -join ', '
$launcherContent = @(
    '# Auto-generated by scripts/windows/install_service.ps1 - do not store secrets here.'
    '$ErrorActionPreference = ''Continue'''
    "New-Item -ItemType Directory -Force -Path $(Quote-PSLiteral (Split-Path -Parent $LogPath)) | Out-Null"
    "New-Item -ItemType Directory -Force -Path $(Quote-PSLiteral $KvDir) | Out-Null"
    "Set-Location -LiteralPath $(Quote-PSLiteral $RepoRoot)"
    '$env:PYTHONUTF8 = ''1'''
    "if ($(Quote-PSLiteral $ApiKeyEnv) -and -not [Environment]::GetEnvironmentVariable($(Quote-PSLiteral $ApiKeyEnv), 'Process')) {"
    "    `$k = [Environment]::GetEnvironmentVariable($(Quote-PSLiteral $ApiKeyEnv), 'Machine')"
    "    if (`$k) { [Environment]::SetEnvironmentVariable($(Quote-PSLiteral $ApiKeyEnv), `$k, 'Process') }"
    '}'
    "`$py = $(Quote-PSLiteral $PyExe)"
    "`$argList = @($argListLiteral)"
    "& `$py @argList *>> $(Quote-PSLiteral $LogPath)"
    'exit $LASTEXITCODE'
) -join "`r`n"

$parseErrors = $null
[System.Management.Automation.Language.Parser]::ParseInput($launcherContent, [ref]$null, [ref]$parseErrors) | Out-Null
if ($parseErrors -and $parseErrors.Count -gt 0) {
    Write-Error ("[ugen300] Internal error: generated launcher failed PowerShell parse: " + ($parseErrors -join '; '))
    exit 1
}

$actionArg = "-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$LauncherPath`""
$action = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument $actionArg -WorkingDirectory $RepoRoot
$trigger = New-ScheduledTaskTrigger -AtStartup
$principal = New-ScheduledTaskPrincipal -UserId 'NT AUTHORITY\SYSTEM' -LogonType ServiceAccount -RunLevel Highest
$settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -ExecutionTimeLimit (New-TimeSpan -Seconds 0) `
    -RestartCount 3 `
    -RestartInterval (New-TimeSpan -Minutes 1) `
    -MultipleInstances IgnoreNew

if ($DryRun) {
    Write-Output "[dry-run] RepoRoot      : $RepoRoot"
    Write-Output "[dry-run] TaskName      : $TaskName"
    Write-Output "[dry-run] Principal     : $($principal.UserId) ($($principal.RunLevel))"
    Write-Output "[dry-run] Trigger       : AtStartup"
    Write-Output "[dry-run] Exec          : powershell.exe $actionArg"
    Write-Output "[dry-run] Server args   : $($serverArgs -join ' ')"
    Write-Output "[dry-run] ApiKeyEnv     : $ApiKeyEnv (read from Machine env at runtime, never stored in XML)"
    Write-Output "[dry-run] Log file      : $LogPath"
    Write-Output "[dry-run] ExecutionLimit: $($settings.ExecutionTimeLimit) (PT0S = unlimited)"
    Write-Output "[dry-run] Restart       : count=$($settings.RestartCount) interval=$($settings.RestartInterval)"
    Write-Output "[dry-run] Launcher AST  : OK (0 parse errors)"
    Write-Output "[dry-run] Validated scheduled-task objects cleanly (nothing registered)."
    exit 0
}

if (-not (Test-IsAdmin)) {
    Write-Error "[ugen300] Installing a SYSTEM AtStartup task requires an elevated PowerShell prompt (Run as Administrator). Re-run with -DryRun to preview without elevation."
    exit 1
}

New-Item -ItemType Directory -Force -Path $ServiceDir | Out-Null
Set-Content -LiteralPath $LauncherPath -Value $launcherContent -Encoding UTF8

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $action `
    -Trigger $trigger `
    -Principal $principal `
    -Settings $settings `
    -Description 'ASUS UGen300 (Hailo-10H) OpenAI-compatible NPU server (P3 AtStartup SYSTEM)' `
    -Force | Out-Null

Write-Output "[ugen300] Registered SYSTEM AtStartup task '$TaskName'."
Write-Output "[ugen300] Launcher: $LauncherPath"
Write-Output "[ugen300] Logs    : $LogPath"

if (-not $NoStart) {
    Start-ScheduledTask -TaskName $TaskName
    Start-Sleep -Seconds 2
    $state = (Get-ScheduledTask -TaskName $TaskName).State
    Write-Output "[ugen300] Started '$TaskName' (State=$state). Check http://$HostAddr`:$Port/health"
} else {
    Write-Output "[ugen300] -NoStart specified; start later with: Start-ScheduledTask -TaskName '$TaskName'"
}
