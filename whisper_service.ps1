# Whisper server as a Windows scheduled task ("service").
# Layer: operations script (Task Scheduler task and firewall rule for the server; no server logic).
# Usage (PowerShell in C:\Projects\whisper-server; install / uninstall / firewall need "Run as administrator"):
#   .\whisper_service.ps1 install        # task: start at boot (+1 min), no login needed, no time limit
#   .\whisper_service.ps1 install -S4U   # same, but without storing the Windows password
#   .\whisper_service.ps1 firewall       # allow the port from the local network and Tailscale
#   .\whisper_service.ps1 start | stop | restart | status | log | uninstall
param(
    [Parameter(Position = 0)]
    [ValidateSet("install", "uninstall", "start", "stop", "restart", "status", "log", "firewall")]
    [string]$Action = "status",
    [switch]$S4U,
    [string]$TaskName = "WhisperServer"
)

$ErrorActionPreference = "Stop"
$Dir = $PSScriptRoot
$Script = Join-Path $Dir "whisper_server.py"

function Get-Port {
    $envFile = Join-Path $Dir "whisper.env"
    if (Test-Path -LiteralPath $envFile) {
        $line = Get-Content -LiteralPath $envFile | Where-Object { $_ -match '^\s*PORT\s*=' } | Select-Object -First 1
        if ($line) { return [int](($line -split '=', 2)[1].Trim().Trim('"')) }
    }
    return 9000
}

function Assert-Admin {
    $p = New-Object Security.Principal.WindowsPrincipal([Security.Principal.WindowsIdentity]::GetCurrent())
    if (-not $p.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
        throw "Run PowerShell as Administrator for '$Action'."
    }
}

function Find-Python {
    $cmd = Get-Command python.exe -ErrorAction SilentlyContinue
    if (-not $cmd -or $cmd.Source -like "*WindowsApps*") {
        throw "python.exe not found in PATH (or only the Microsoft Store alias)."
    }
    return $cmd.Source
}

function Get-ServerProcesses {
    @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -like "*whisper_server.py*" })
}

function Get-Health {
    try { return Invoke-RestMethod -Uri "http://localhost:$(Get-Port)/health" -TimeoutSec 3 } catch { return $null }
}

function Install-Task {
    Assert-Admin
    $py = Find-Python
    $prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    & $py -c "import faster_whisper, fastapi, uvicorn, multipart" 2>$null | Out-Null
    $ok = ($LASTEXITCODE -eq 0); $ErrorActionPreference = $prev
    if (-not $ok) {
        throw "Packages missing for ${py}: pip install faster-whisper fastapi uvicorn[standard] python-multipart"
    }
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue

    $action = New-ScheduledTaskAction -Execute $py -Argument "`"$Script`"" -WorkingDirectory $Dir
    $trigger = New-ScheduledTaskTrigger -AtStartup
    $trigger.Delay = "PT1M"
    $settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) `
        -RestartCount 5 -RestartInterval (New-TimeSpan -Minutes 1) `
        -MultipleInstances IgnoreNew -StartWhenAvailable `
        -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    $user = "$env:USERDOMAIN\$env:USERNAME"

    if ($S4U) {
        $principal = New-ScheduledTaskPrincipal -UserId $user -LogonType S4U -RunLevel Limited
        Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger `
            -Settings $settings -Principal $principal | Out-Null
    } else {
        $cred = Get-Credential -UserName $user -Message "Windows password for $user (Task Scheduler stores it to start the server without login)"
        Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings `
            -User $user -Password $cred.GetNetworkCredential().Password -RunLevel Limited | Out-Null
    }
    Write-Host "Task '$TaskName' installed: $py `"$Script`" at startup (+1 min)." -ForegroundColor Green
    Write-Host "Start it now: .\whisper_service.ps1 start"
}

function Start-Server {
    if (Get-Health) { Write-Host "Already running."; return }
    Start-ScheduledTask -TaskName $TaskName
    Write-Host -NoNewline "Starting"
    for ($i = 0; $i -lt 30; $i++) {
        Start-Sleep -Seconds 2
        Write-Host -NoNewline "."
        if (Get-Health) { Write-Host " up." -ForegroundColor Green; return }
    }
    Write-Host " no response in 60 s. Check: .\whisper_service.ps1 log" -ForegroundColor Red
}

function Stop-Server {
    Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    foreach ($p in Get-ServerProcesses) { Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue }
    Start-Sleep -Seconds 2
    if (Get-ServerProcesses) { Write-Host "Some server processes are still running." -ForegroundColor Red }
    else { Write-Host "Stopped." }
}

function Show-Status {
    $t = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    if ($t) {
        $i = $t | Get-ScheduledTaskInfo
        Write-Host ("Task:    {0}, last run {1}, last result 0x{2:X}" -f $t.State, $i.LastRunTime, $i.LastTaskResult)
    } else {
        Write-Host "Task:    not installed (.\whisper_service.ps1 install)"
    }
    # @(...): one process comes back unwrapped, and a CimInstance has no .Count in PowerShell 5.1
    $procs = @(Get-ServerProcesses)
    if ($procs.Count) { Write-Host ("Process: running, PID " + (($procs | ForEach-Object { $_.ProcessId }) -join ", ")) }
    else { Write-Host "Process: not running" }
    $port = Get-Port
    $h = Get-Health
    if ($h) {
        Write-Host "Health:  ok, device=$($h.device), compute=$($h.compute_type), queued jobs=$($h.jobs_queued)" -ForegroundColor Green
        foreach ($m in $h.models.PSObject.Properties) {
            Write-Host "         model $($m.Name): loaded=$($m.Value.loaded), idle $($m.Value.idle_seconds)s"
        }
    } else {
        Write-Host "Health:  no response on port $port" -ForegroundColor Red
    }
    $ips = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
        Where-Object { $_.IPAddress -notlike "127.*" -and $_.IPAddress -notlike "169.254.*" }
    foreach ($ip in $ips) { Write-Host "URL:     http://$($ip.IPAddress):$port  ($($ip.InterfaceAlias))" }
}

function Add-FirewallRule {
    Assert-Admin
    $port = Get-Port
    $name = "Whisper server $port"
    Get-NetFirewallRule -DisplayName $name -ErrorAction SilentlyContinue | Remove-NetFirewallRule
    New-NetFirewallRule -DisplayName $name -Direction Inbound -Protocol TCP -LocalPort $port -Action Allow `
        -Profile Any -RemoteAddress @("LocalSubnet", "100.64.0.0/10") | Out-Null
    Write-Host "Firewall: TCP $port allowed from the local subnet and Tailscale (100.64.0.0/10)." -ForegroundColor Green
}

switch ($Action) {
    "install"   { Install-Task }
    "uninstall" { Assert-Admin; Stop-Server; Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false; Write-Host "Task removed." }
    "start"     { Start-Server }
    "stop"      { Stop-Server }
    "restart"   { Stop-Server; Start-Server }
    "status"    { Show-Status }
    "log"       { Get-Content -LiteralPath (Join-Path $Dir "whisper.log") -Tail 50 -Wait -Encoding UTF8 }
    "firewall"  { Add-FirewallRule }
}
