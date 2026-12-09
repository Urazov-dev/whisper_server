# Keeps YouTube cookies fresh: opens Chrome with the profile that has chrome-extension\ installed.
# Layer: operations script (Task Scheduler task that opens Chrome with the cookies extension).
#   .\chrome_cookies_task.ps1 install -ProfileDir "Profile 1"   # at logon and daily at 10:00
#   .\chrome_cookies_task.ps1 run -ProfileDir "Profile 1" | uninstall
param(
    [ValidateSet("install", "uninstall", "run")][string]$Action = "run",
    [string]$ProfileDir = "Profile 1",
    [string]$DailyAt = "10:00"
)
$ErrorActionPreference = "Stop"
$task = "WhisperYoutubeCookies"
if ($Action -eq "uninstall") { Unregister-ScheduledTask $task -Confirm:$false; return }
if ($Action -eq "install") {
    $user = [Security.Principal.WindowsIdentity]::GetCurrent().Name
    $arg = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$PSCommandPath`" run -ProfileDir `"$ProfileDir`""
    $logon = New-ScheduledTaskTrigger -AtLogOn -User $user
    $logon.Delay = "PT1M"   # let the Whisper server start first
    $p = @{
        TaskName  = $task
        Action    = New-ScheduledTaskAction -Execute "powershell.exe" -Argument $arg
        Trigger   = @($logon, (New-ScheduledTaskTrigger -Daily -At $DailyAt))
        Principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
        Settings  = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    }
    Register-ScheduledTask @p -Force | Out-Null
    Write-Host "Task $task installed for $ProfileDir"
    return
}
# The extension rewrites cookies.txt every 15 min while its profile is open: fresh file = nothing to do.
$file = Join-Path $PSScriptRoot "cookies.txt"
$first = Get-Process chrome -ErrorAction SilentlyContinue | Sort-Object StartTime | Select-Object -First 1
if ($first -and (Test-Path $file)) {
    $t = (Get-Item $file).LastWriteTime
    if ($t -gt $first.StartTime -and $t -gt (Get-Date).AddMinutes(-40)) { Write-Host "Cookies are fresh"; return }
}
$exe = @("$env:ProgramFiles\Google\Chrome\Application\chrome.exe",
         "${env:ProgramFiles(x86)}\Google\Chrome\Application\chrome.exe",
         "$env:LOCALAPPDATA\Google\Chrome\Application\chrome.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $exe) { throw "Chrome not found" }
if (-not (Test-Path "$env:LOCALAPPDATA\Google\Chrome\User Data\$ProfileDir")) { throw "No Chrome profile $ProfileDir" }
Start-Process $exe -WindowStyle Minimized -ArgumentList "--profile-directory=`"$ProfileDir`"", "--new-window", "https://www.youtube.com/"
