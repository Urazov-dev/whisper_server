# Whisper client.
# Layer: client (separate program; parses parameters and calls the server API, no server logic).
#   Mode A (default): file OR folder on the SERVER disk -> results saved next to each audio on the server.
#   -Upload: file OR folder on THIS computer -> uploaded over HTTP, result saved next to the local file
#            (one format per run, default md; uses curl.exe). Use it from other computers.
# Usage:
#   .\transcribe.ps1 "D:\rec\talk.mp3" -Language ru
#   .\transcribe.ps1 "D:\rec"                       # all audio/video files in the folder
#   .\transcribe.ps1 "D:\rec" -Recursive            # including subfolders
#   .\transcribe.ps1 "D:\rec" -Formats md,srt,json -Overwrite
#   .\transcribe.ps1 "D:\rec" -Hotwords "Claude, LLM, RAG, Astra"
#   .\transcribe.ps1 "C:\Users\me\rec.m4a" -Upload -Server http://192.168.1.50:9000
#   $env:WHISPER_SERVER = "http://192.168.1.50:9000"   # set once per session instead of -Server
# Folder mode skips files that already have results (unless -Overwrite).
# Without -Prompt/-Hotwords the server uses whisper_prompt.txt / whisper_hotwords.txt
# found in the audio folder or its parents (up to the folder you passed).
param(
    [Parameter(Mandatory = $true, Position = 0)][string]$Path,
    [string]$Language = "",
    [string[]]$Formats = @(),
    [string]$Model = "",
    [string]$OutputDir = "",
    [string]$Prompt = "",
    [string]$Hotwords = "",
    [string]$Server = $(if ($env:WHISPER_SERVER) { $env:WHISPER_SERVER } else { "http://localhost:9000" }),
    [string]$ApiKey = $env:WHISPER_API_KEY,
    [switch]$Recursive,
    [switch]$Overwrite,
    [switch]$Upload
)

$ErrorActionPreference = "Stop"
if (Test-Path -LiteralPath $Path) { $Path = (Resolve-Path -LiteralPath $Path).Path }

if ($Upload) {
    $curl = (Get-Command curl.exe -ErrorAction SilentlyContinue).Source
    if (-not $curl) { Write-Host "curl.exe not found (Windows 10 1803+ has it)." -ForegroundColor Red; exit 1 }
    if (-not (Test-Path -LiteralPath $Path)) { Write-Host "Not found: $Path" -ForegroundColor Red; exit 1 }
    $exts = @(".mp3", ".wav", ".m4a", ".ogg", ".opus", ".flac", ".aac", ".wma", ".webm", ".mp4", ".mkv", ".mov", ".avi", ".m4v")
    $item = Get-Item -LiteralPath $Path
    if ($item.PSIsContainer) {
        $files = @(Get-ChildItem -LiteralPath $Path -File -Recurse:$Recursive | Where-Object { $exts -contains $_.Extension.ToLower() })
    } else { $files = @($item) }
    $fmt = if ($Formats.Count) { $Formats[0] } else { "md" }
    $map = @{ md = "md"; txt = "text"; srt = "srt"; vtt = "vtt"; json = "verbose_json" }
    if (-not $map.ContainsKey($fmt)) { Write-Host "Format for -Upload: md, txt, srt, vtt or json" -ForegroundColor Red; exit 1 }
    $tmp = [IO.Path]::GetTempFileName()
    $failed = 0
    foreach ($f in $files) {
        $outDir = if ($OutputDir) { $OutputDir } else { $f.DirectoryName }
        $out = Join-Path $outDir ($f.BaseName + "." + $fmt)
        if ((Test-Path -LiteralPath $out) -and -not $Overwrite) { Write-Host "Skipped (exists): $out" -ForegroundColor DarkGray; continue }
        $a = @("-sS", "--fail", "-o", $out, "-F", "file=@$($f.FullName)", "-F", "response_format=$($map[$fmt])")
        if ($Language) { $a += @("-F", "language=$Language") }
        if ($Model)    { $a += @("-F", "model=$Model") }
        if ($ApiKey)   { $a += @("-H", "Authorization: Bearer $ApiKey") }
        # prompt / hotwords: from parameters or from glossary files next to the audio; sent via UTF-8 files
        foreach ($pair in @(@("prompt", $Prompt, "whisper_prompt.txt"), @("hotwords", $Hotwords, "whisper_hotwords.txt"))) {
            $val = $pair[1]
            $hint = Join-Path $f.DirectoryName $pair[2]
            if (-not $val -and (Test-Path -LiteralPath $hint)) { $val = (Get-Content -LiteralPath $hint -Raw -Encoding UTF8).Trim() }
            if ($val) {
                $hf = "$tmp.$($pair[0])"
                [IO.File]::WriteAllText($hf, $val, (New-Object Text.UTF8Encoding($false)))
                $a += @("-F", "$($pair[0])=<$hf")
            }
        }
        Write-Host "Uploading $($f.Name) ($([int]($f.Length / 1MB)) MB), waiting for the result..."
        $t0 = Get-Date
        & $curl @a "$Server/v1/audio/transcriptions"
        $sec = [int]((Get-Date) - $t0).TotalSeconds
        if ($LASTEXITCODE -ne 0) { $failed++; Write-Host "ERR $($f.Name) (curl exit $LASTEXITCODE)" -ForegroundColor Red }
        else { Write-Host "OK  $out  (${sec}s)" -ForegroundColor Green }
    }
    Remove-Item -LiteralPath $tmp, "$tmp.prompt", "$tmp.hotwords" -ErrorAction SilentlyContinue
    if ($failed) { exit 1 } else { exit 0 }
}

$body = @{ path = $Path; overwrite = [bool]$Overwrite; recursive = [bool]$Recursive }
if ($Formats.Count) { $body.formats = ($Formats -join ",") }
if ($Language)      { $body.language = $Language }
if ($Model)         { $body.model = $Model }
if ($OutputDir)     { $body.output_dir = $OutputDir }
if ($Prompt)        { $body.prompt = $Prompt }
if ($Hotwords)      { $body.hotwords = $Hotwords }

$headers = @{}
if ($ApiKey) { $headers.Authorization = "Bearer $ApiKey" }

$json = $body | ConvertTo-Json -Compress
try {
    $resp = Invoke-RestMethod -Method Post -Uri "$Server/v1/local/transcribe" -Headers $headers `
        -ContentType "application/json; charset=utf-8" -Body ([Text.Encoding]::UTF8.GetBytes($json))
} catch {
    Write-Host "ERROR: $($_.ErrorDetails.Message)" -ForegroundColor Red
    exit 1
}

foreach ($s in @($resp.skipped)) { if ($s) { Write-Host "Skipped (results exist): $s" -ForegroundColor DarkGray } }
$ids = @($resp.jobs | ForEach-Object { $_.id })
if (-not $ids.Count) { Write-Host "Nothing to do."; exit 0 }
Write-Host "Queued $($ids.Count) file(s)."

$t0 = Get-Date
do {
    Start-Sleep -Seconds 5
    $all = Invoke-RestMethod -Uri "$Server/v1/jobs" -Headers $headers
    $mine = @($all | Where-Object { $ids -contains $_.id })
    $done = @($mine | Where-Object { $_.status -in @("done", "error") }).Count
    $running = $mine | Where-Object { $_.status -eq "running" } | Select-Object -First 1
    $overall = [int](($done * 100 + $(if ($running) { $running.progress } else { 0 })) / $ids.Count)
    $elapsed = [int]((Get-Date) - $t0).TotalSeconds
    $status = "$done/$($ids.Count) done, ${elapsed}s"
    if ($running) { $status += " | now: $(Split-Path $running.path -Leaf) $($running.progress)%" }
    Write-Progress -Activity "Whisper" -Status $status -PercentComplete $overall
} while ($done -lt $ids.Count)
Write-Progress -Activity "Whisper" -Completed

$failed = 0
foreach ($j in $mine) {
    if ($j.status -eq "done") {
        Write-Host "OK  $(Split-Path $j.path -Leaf)  [$($j.language), $($j.duration)s]" -ForegroundColor Green
        $j.outputs | ForEach-Object { Write-Host "      $_" }
    } else {
        $failed++
        Write-Host "ERR $(Split-Path $j.path -Leaf): $($j.error)" -ForegroundColor Red
    }
}
if ($failed) { exit 1 }
