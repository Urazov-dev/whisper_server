# Whisper Server — manual

<!-- INDEX:START -->
## Index

For AI agents and people: do not read the whole file. Find the section in the table and read only
its lines (e.g. `Read MANUAL.md offset=<start> limit=<count>`
or `Get-Content MANUAL.md | Select-Object -Skip <start-1> -First <count>`).
Rebuild the index after edits: `python "<scripts>/update_manual_index.py" MANUAL.md`
(`<scripts>` is the scripts folder of the dev-workflow plugin, named at session start).

| Lines | Section | About |
|---|---|---|
| 36–71 | 1. Overview and files | What it is, the three modes (disk, HTTP, link), storage, the files in C:\Projects\whisper-server. |
| 72–94 | 2. Installation | Python packages, CUDA libraries for NVIDIA, checking the GPU is visible. |
| 95–134 | 3. Settings | The whisper.env file: model, port, timeout, languages, key, allowed folders, log. |
| 135–190 | 4. Start and autostart | The server as a Task Scheduler task: install, start/stop/status/log, manual start for debugging, PC sleep. |
| 191–254 | 5. Network access and remote work | Firewall, server address, working from a laptop or phone, the /docs page, access from outside home via Tailscale. |
| 255–308 | 6. Mode A — a file or folder on disk, result next to it | transcribe.bat (drag-and-drop), transcribe.ps1: file, folder, subfolders, formats, naming and skipping finished files. |
| 309–330 | 7. Mode B — HTTP upload | curl examples, saving the response to a file, use as an OpenAI API. |
| 331–404 | 8. API | All endpoints and their parameters. |
| 405–437 | 9. Models and languages | Which model to choose for ru/en/he, language auto-detection, hints. |
| 438–450 | 10. Memory and model unloading | How lazy loading works, the idle timeout, manual unload, saving VRAM. |
| 451–487 | 11. Long recordings | Advice for recordings of several hours: mode A, processing time, progress. |
| 488–508 | 12. Troubleshooting | Typical errors and what to do. |
| 509–517 | 13. Security | What is open on the network and how to restrict it. |
| 518–554 | 14. The .md format for analysis | Structure of a markdown transcript: frontmatter, block index by lines, paragraphs with timecodes. |
| 555–570 | 15. Alternatives: whisper.cpp | A lighter server than the Python one, and what it would lack. |
| 571–589 | 16. Burn-in — first start step by step | A checklist to verify the server from scratch: dependencies, GPU, a short file, a folder, a long recording, network, autostart. |
| 590–621 | 17. Hints: prompt, hotwords, glossaries | How to tell Whisper about terms and names: parameters, glossary files in folders, limits. |
| 622–692 | 18. Mode C — transcription by link | YouTube and other sites, playlists, Google Drive and Yandex Disk (files and folders with subfolders); video is not saved; a zip with the folder structure. |
| 693–763 | 19. Summaries and page language | The "Summary" button: transcribe and write a bullet summary with the local model (llama-server, qwen-text); the EN/RU switch. |
| 764–773 | 20. Developer tools | Index rebuild, stale doc references, review quote checks, tests. |
<!-- INDEX:END -->

## 1. Overview and files
> What it is, the three modes (disk, HTTP, link), storage, the files in C:\Projects\whisper-server.

A local speech-to-text server built on faster-whisper (Whisper accelerated with CTranslate2) and FastAPI.
Main languages: Russian, English, Hebrew. The model is loaded into VRAM on the first request
and unloaded after 30 minutes idle. Whisper and the text model take turns on the
GPU: Whisper is unloaded before a summary, and a shared llama-server whose model is loaded and idle is stopped before
a transcription (its next caller starts it again).

Modes:
- **Mode A — a file or folder on the server disk.** You pass the path to an audio file or a folder; the result
  (md + srt by default) is saved next to each source. Background jobs in a queue, with progress.
  For long recordings and batch processing.
- **Mode B — HTTP upload.** The file is sent in the request, the text comes back in the response.
  The API is OpenAI-compatible (`/v1/audio/transcriptions`). For other computers, scripts, apps.
- **Mode C — by link.** YouTube and other sites, playlists, Google Drive, Yandex Disk (files and folders
  with subfolders). The video is never saved — the audio is streamed into recognition; several files → a zip
  with the folder structure (section 18).

Everything the server saves itself (web page uploads, link results) goes to the storage
`D:\Storage\Whisper\<date>\`, or, without drive D:, to `inbox\` next to the server (`INBOX_DIR`, section 3).

Files in `C:\Projects\whisper-server\`:

| File | Purpose |
|---|---|
| `whisper_server.py` | server entry point (reads `whisper.env`, starts the queue and the web server) |
| `app\` | server code: `api.py` endpoints, `auth.py` API key, `config.py` settings; feature folders: `jobs\` queue, execution and saving of jobs (`md_summary.py` — the summary-only job, `md_summary_route.py` — its endpoint); `sources\` YouTube, Google Drive, Yandex Disk; `transcription\` Whisper and ffmpeg; `results\` formats and result files; `summary\` summaries; `files\` local files, uploads, the web page; `names\` safe file names; `errors\` shared exceptions; `clock\` time stamps; `startup\` start-up helpers. Start it with `whisper_server.py` as before |
| `web\` | the web page (`index.html`, `app.js`, `tokens.css`, `components.css`, `style.css`; the look is described in `DESIGN.md`) |
| `whisper.env` | server settings (`KEY=value`) |
| `whisper_service.ps1` | manages the server as a Task Scheduler task: install / start / stop / restart / status / log / firewall |
| `start_whisper.bat` | manual start in a console window (for debugging) |
| `transcribe.ps1` | client: mode A (file/folder on the server) or `-Upload` (file/folder on this computer) |
| `transcribe.bat` | drop files or folders onto it with the mouse → mode A |
| `MANUAL.md` | this manual |
| `models\` | downloaded models (created automatically) |
| `whisper.log` | server log (rotation: 10 MB × 5 files) |

## 2. Installation
> Python packages, CUDA libraries for NVIDIA, checking the GPU is visible.

Requires: Windows, Python 3.9–3.13, an NVIDIA GPU with a driver that supports CUDA 12 (without a GPU it runs on the CPU, slowly).
Audio is decoded with ffmpeg from PATH (or `FFMPEG_PATH`); without it — with PyAV from faster-whisper.
Check: `ffmpeg -version`; the `decoder` field in `/health` shows which one is used.

```powershell
pip install faster-whisper fastapi "uvicorn[standard]" python-multipart
pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"
pip install requests yt-dlp yt-dlp-ejs        # mode C (by link)
winget install DenoLand.Deno                  # JS engine for yt-dlp (needed for YouTube)
```

The server adds the DLLs from the `nvidia-*` packages to the search path itself — no separate CUDA Toolkit is needed.

GPU check:
```powershell
nvidia-smi
python -c "import ctranslate2; print(ctranslate2.get_cuda_device_count(), ctranslate2.get_supported_compute_types('cuda'))"
```
Expected: `1` (or more) and `float16` in the list.

## 3. Settings
> The whisper.env file: model, port, timeout, languages, key, allowed folders, log.

Set in `C:\Projects\whisper-server\whisper.env` as `NAME=value` lines (`#` — comment). Environment variables,
if set, win over the file. After a change: `.\whisper_service.ps1 restart`.

| Variable | Default | Meaning |
|---|---|---|
| `HOST` | `0.0.0.0` | interface to listen on (`0.0.0.0` = reachable from the network) |
| `PORT` | `9000` | port |
| `WHISPER_MODEL` | `large-v3` | default model |
| `ALLOWED_MODELS` | `large-v3,large-v3-turbo,ivrit-ai/whisper-large-v3-turbo-ct2` | models that may be requested; empty = any |
| `LANGUAGES` | `ru,en,he` | languages to choose from when auto-detecting |
| `IDLE_TIMEOUT` | `1800` | seconds idle before the model is unloaded |
| `UNLOAD_AFTER_QUEUE` | `1` | unload the model as soon as no job is running or waiting; `0`, `false`, `no`, `off` — only after `IDLE_TIMEOUT` |
| `DEVICE` | `auto` | `auto` / `cuda` / `cpu` |
| `COMPUTE_TYPE` | `float16` on GPU, `int8` on CPU | `int8_float16` — half the VRAM, almost the same quality |
| `BEAM_SIZE` | `5` | search width; 1 = faster, slightly worse |
| `BATCH_SIZE` | `16` | batched mode (`batched=true`, section 11): how many chunks the GPU processes at once; smaller — less VRAM |
| `CPU_THREADS` | `0` (auto) | threads for CPU mode |
| `MODEL_DIR` | `.\models` | where models are downloaded |
| `API_KEY` | empty | if set, every request needs `Authorization: Bearer <key>` |
| `ALLOWED_ROOTS` | empty (any) | folders for mode A, separated by `;`, e.g. `D:\;E:\Audio` |
| `LOG_FILE` | `.\whisper.log` | rotating log file; empty = console only |
| `INBOX_DIR` | `D:\Storage\Whisper`, without drive D: — `.\inbox` | storage: web uploads and their results, link results and zips (`<date>\`), mode B temp files (`_tmp\`) |
| `URL_MAX_ITEMS` | `500` | mode C: max files per link (folder, playlist) |
| `YTDLP_FORMAT` | `bestaudio/best` | mode C: which yt-dlp format to take (audio only if the site offers it) |
| `MAX_JOBS_KEPT` | `200` | how many finished jobs `/v1/jobs` remembers |
| `STATE_FILE` | `.\jobs_state.json` | the queue and job list on disk — survive a restart and a power loss (section 4); empty = memory only |
| `MAX_RESUMES` | `3` | how many times in a row a job may be interrupted without progress and still continue; then it becomes an error (protection against a file that crashes the server). For a folder link the counter resets after each finished file |
| `URL_RETRIES` | `3` | mode C: how many times to retry a download on a lost connection (network errors only) |
| `URL_RETRY_DELAY` | `30` | mode C: pause before a retry, seconds; grows: 30, 60, 90 |
| `COOKIES_FILE` | `.\cookies.txt` | mode C: YouTube cookies for the "not a bot" check (section 18); empty = do not use |
| `YT_BLOCK_DELAYS` | `30,60,120,240` | mode C: after how many minutes to retry a job YouTube blocked; empty = fail at once |
| `DEFAULT_FORMATS` | `md,srt` | default mode A formats |
| `MD_BLOCK_MINUTES` | `10` | block size in `.md` (one index row per block) |
| `MD_PARAGRAPH_GAP` | `2.0` | pause in seconds that starts a new paragraph in `.md` |
| `MD_PARAGRAPH_MAX` | `60` | max paragraph length in `.md`, seconds |


## 4. Start and autostart
> The server as a Task Scheduler task: install, start/stop/status/log, manual start for debugging, PC sleep.

The server runs as the Task Scheduler task `WhisperServer`: it starts when the PC boots (after 1 min),
without a Windows logon, without a time limit, with retries on failure. Managed by `whisper_service.ps1`.

Install (once, PowerShell **as administrator**):
```powershell
cd C:\Projects\whisper-server
Get-ChildItem *.ps1 | Unblock-File
.\whisper_service.ps1 install      # asks for the Windows password: the Task Scheduler stores it to run without a logon
.\whisper_service.ps1 firewall     # open the port for the local network and Tailscale
.\whisper_service.ps1 start
.\whisper_service.ps1 status
```
Without storing the password: `.\whisper_service.ps1 install -S4U` ("do not store password" mode; if the server
then cannot see pip packages or models, reinstall with plain `install`). If Windows logon uses a PIN without a password
(Microsoft account), enter the Microsoft account password in the dialog.

Everyday use (normal PowerShell):

| Command | What it does |
|---|---|
| `.\whisper_service.ps1 status` | task state, PID, `/health`, loaded models, addresses to connect to |
| `.\whisper_service.ps1 start` / `stop` / `restart` | start / stop (including the Python process) / restart |
| `.\whisper_service.ps1 log` | the last 50 log lines and then live (Ctrl+C to exit) |
| `.\whisper_service.ps1 uninstall` | remove the task (as administrator) |

**Fault tolerance.** The queue and the job list are saved to `jobs_state.json` (`STATE_FILE`) on every change.
After a `restart`, a crash or a power loss the server comes back by itself (at boot and through Task Scheduler
retries) and:
- returns finished and failed jobs to the list — links to results and zips work again;
- queues the jobs that were waiting and continues the interrupted one. The interrupted file is transcribed again from the start;
  for a folder or playlist link finished files are not repeated — work continues with the next one,
  failed files are tried again, the final zip gets everything. In the list such a job is marked
  "resumed after restart";
- if a job was interrupted more than `MAX_RESUMES` times in a row without finishing a single file, it is marked as an error and the queue moves on.

A broken `jobs_state.json` (not JSON) is renamed to `jobs_state.json.bad` and the server starts with an empty list.
If the file cannot be read at start (an antivirus holds it longer than ~2 s), the server starts with an empty list,
and before the first save renames the old file to `jobs_state.json.locked-<date-time>`: the jobs in it are not
resumed, but they are not lost either. While the file is still held, the state is not saved.

A lost internet connection during a link job: the file list and each file download are retried up to `URL_RETRIES` times
with pauses of 30, 60, 90 s (the job stage shows "no connection? retry 1/3 …"). If that does not help, the file goes to the errors and the job
moves on. Permanent errors (video deleted, link not supported, no ffmpeg) are not retried. Not recovered: an interrupted
web page upload (upload again) and a synchronous `POST /v1/audio/transcriptions` (the client repeats the request).

Manual start for debugging — `start_whisper.bat` (a console window). Run `.\whisper_service.ps1 stop` first, otherwise the port is busy.

To keep the server always available, the PC must not sleep:
```powershell
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0
```

## 5. Network access and remote work
> Firewall, server address, working from a laptop or phone, the /docs page, access from outside home via Tailscale.

**Open the port** (as administrator): `.\whisper_service.ps1 firewall`. The rule allows TCP 9000 only from
the local subnet and from the Tailscale network (`100.64.0.0/10`), for any network profile.

**Server address:** `.\whisper_service.ps1 status` prints lines like `URL: http://192.168.x.x:9000`.
To keep the address fixed, reserve the IP for the PC in the router (DHCP reservation). The PC name often works too: `http://<PC-name>:9000`.

Check from another device: open `http://<IP>:9000/health` in a browser.

**Ways to work remotely:**

| Where the files are | How | Result |
|---|---|---|
| **any device with a browser (simplest)** | open `http://<IP>:9000/` → choose files → "Transcribe" | progress on the page, md/srt links to download; copies in the storage `<date>\` folder |
| files on a laptop | `.\transcribe.ps1 "C:\rec\talk.m4a" -Upload -Server http://<IP>:9000` (copy `transcribe.ps1` to the laptop) | next to the file on the laptop, one format (`md` by default) |
| files already on the server (or in a server share) | `.\transcribe.ps1 "D:\rec" -Server http://<IP>:9000` | next to the files on the server, md + srt |
| for developers | `http://<IP>:9000/docs` — interactive API docs (Swagger) | — |
| scripts, apps | OpenAI-compatible API, `base_url = http://<IP>:9000/v1` (section 7) | in the response |

The web page `/`:
- several files at once, language (auto / mixed / ru / en / he), formats, mode (per file — more accurate,
  batched — 3–4× faster; the choice is remembered in the browser), terms and a hint;
- the upload shows a percentage; after it the files are transcribed in the background — the page can be closed and opened later;
- the job list: 20 per page, up to 10 pages, running and waiting jobs first; older finished jobs leave the list
  (`MAX_JOBS_KEPT`), the files on disk stay. The list (including jobs started through `transcribe.ps1`) refreshes every 4 s; finished jobs have file links;
- next to the title — an indicator: a green dot while the server works; for a folder or playlist link —
  the file number `2/76`, for a single file — a percentage; `+3 queued` if other jobs wait. The tooltip shows
  what exactly is being transcribed. The counter is also visible in the tab title. A hollow grey dot — the queue is empty (or the page has not
  received the first answer yet). A yellow square — the server has not answered for 8 s ("no connection"), refused (`no access` — an API key is needed,
  `error 500`) or answered with something other than JSON ("bad response"); the check repeats every 4 s;
- ■ stops a job, ▶ / ↻ runs it again, ✕ removes it from the list — with or without its result files (a running job is stopped first); the source file is never deleted;
- if `API_KEY` is set, enter it under "More → API key" (remembered in the browser);
- uploaded recordings and results accumulate in the storage — clean it up by hand.

`-Upload` in detail:
- folder: `.\transcribe.ps1 "C:\rec" -Upload -Recursive` — all audio/video files, already processed ones are skipped;
- format: `-Formats srt` (one per run; for md and srt — two runs, which is two transcriptions);
- hints: `-Prompt` / `-Hotwords` or the files `whisper_prompt.txt` / `whisper_hotwords.txt` next to the file;
- the request is open for the whole transcription; 3 hours of audio means 10–30 minutes of waiting, the connection must not drop;
- `$env:WHISPER_SERVER = "http://<IP>:9000"` — to avoid writing `-Server` in every command.

A shared folder as an "inbox" (handy for mode A): share e.g. `D:\Inbox` on the server
(Properties → Sharing), copy recordings from the laptop into `\\<PC-name>\Inbox`, then
`.\transcribe.ps1 "D:\Inbox" -Server http://<IP>:9000` — the results appear in the same place, visible from the laptop.

**Away from home.** Do not open the port on the router, use Tailscale. Two options:

| | Tailscale on this PC | Through an already running node (Raspberry Pi) as a subnet router |
|---|---|---|
| Server address from outside | `http://<PC-name>:9000` or `http://100.x.y.z:9000` | the usual home `http://192.168.x.x:9000` |
| Speed | direct connection | all traffic goes through the Pi; a Pi 3 has 100 Mbit/s Ethernet and a weak CPU: uploading a 3-hour recording (~150 MB) takes minutes |
| Dependency | only this PC | the Pi must be running; if it is down, there is no access |
| Setup | install Tailscale, sign in | on the Pi: enable IP forwarding, `sudo tailscale set --advertise-routes=192.168.x.0/24`, approve the route in the Tailscale admin console; Linux clients — `--accept-routes` |
| Firewall | the rule already allows `100.64.0.0/10` | traffic comes from the Pi's local address — `LocalSubnet` fits |

If the Pi already shares the home subnet, nothing needs to be done: the page opens at the home IP.
For access from outside set `API_KEY` in `whisper.env` and pass it: `$env:WHISPER_API_KEY = "<key>"`
(for `transcribe.ps1`) or `-H "Authorization: Bearer <key>"` (curl).

**Managing the server remotely:** `status` / `restart` run on the PC itself — via Remote Desktop
or Tailscale + RDP. Over HTTP only `/health`, `/unload` and the web page are available.

## 6. Mode A — a file or folder on disk, result next to it
> transcribe.bat (drag-and-drop), transcribe.ps1: file, folder, subfolders, formats, naming and skipping finished files.

The path is given **on the server disk**. The result is written into the same folder with the same name:
`D:\rec\talk.mp3` → `D:\rec\talk.md`, `D:\rec\talk.srt`.

**Simplest:** drop files and/or folders onto `transcribe.bat`. The language is detected automatically;
to set it, run `set WHISPER_LANG=ru` in the console first.

**With parameters:**
```powershell
cd C:\Projects\whisper-server
.\transcribe.ps1 "D:\rec\talk.mp3" -Language ru               # one file
.\transcribe.ps1 "D:\rec"                                     # all audio/video in the folder
.\transcribe.ps1 "D:\rec" -Recursive                          # and in subfolders
.\transcribe.ps1 "D:\rec" -Formats md,srt,json                # other formats
.\transcribe.ps1 "D:\rec" -Overwrite                          # redo everything
.\transcribe.ps1 "D:\rec" -OutputDir "D:\transcripts"         # results into another folder (subfolder structure kept)
.\transcribe.ps1 "D:\rec\he.mp3" -Model ivrit-ai/whisper-large-v3-turbo-ct2 -Language he
```
If PowerShell complains about the execution policy: `powershell -ExecutionPolicy Bypass -File .\transcribe.ps1 ...`
or once `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

Rules for existing results:
- **Folder:** files that already have at least one result in a requested format are skipped.
  Running again on the same folder is safe — only new recordings are processed.
- **Single file:** if a result already exists, the new one is saved with a time stamp: `talk_20261128-203015.md`.
- **`-Overwrite`:** everything is overwritten, nothing is skipped.

Processed extensions: mp3, wav, m4a, ogg, opus, flac, aac, wma, webm, mp4, mkv, mov, avi, m4v.
Files are queued and transcribed one by one; the progress bar shows the total percentage and the current file.

| Parameter | Default | Meaning |
|---|---|---|
| `-Language` | auto (from ru/en/he) | `ru`, `en`, `he`, `multi` (mixed languages, section 9) or any Whisper code |
| `-Formats` | `md,srt` | any of `md,txt,srt,vtt,json` or `all` |
| `-Model` | the server model | see section 9 |
| `-OutputDir` | the source folder | where to save the result |
| `-Prompt` | from `whisper_prompt.txt` | context hint, section 17 |
| `-Hotwords` | from `whisper_hotwords.txt` | terms, section 17 |
| `-Recursive` | off | for a folder: include subfolders |
| `-Overwrite` | off | overwrite and skip nothing |
| `-Server` | `http://localhost:9000` or `$env:WHISPER_SERVER` | server address |
| `-ApiKey` | `$env:WHISPER_API_KEY` | key, if `API_KEY` is set |
| `-Upload` | off | file/folder on this computer → HTTP upload, result next to the local file (section 5) |

Mode A also works from another computer (`-Server http://<IP>:9000`), but the path must exist on the server disk.

Formats:
- `md` — for reading and analysis (by people and AI), see section 14;
- `txt` — one phrase per line, no timecodes;
- `srt` / `vtt` — subtitles with exact timecodes for every phrase;
- `json` — language, duration, segments with `start` / `end` / `text` (for programs).

## 7. Mode B — HTTP upload
> curl examples, saving the response to a file, use as an OpenAI API.

```powershell
curl.exe http://localhost:9000/v1/audio/transcriptions -F "file=@D:\rec\talk.mp3" -F "language=ru" -F "response_format=text" -o D:\rec\talk.txt
curl.exe http://<IP>:9000/v1/audio/transcriptions -F "file=@talk.ogg" -F "response_format=srt" -o talk.srt
```
`response_format=md` returns markdown as in section 14.
Without `-o` the result is printed to the console (Russian and Hebrew may look garbled in the PowerShell console; the file is correct).

As an OpenAI-compatible endpoint (Python):
```python
from openai import OpenAI
client = OpenAI(base_url="http://<IP>:9000/v1", api_key="anything-or-API_KEY")
r = client.audio.transcriptions.create(model="whisper-1", file=open("talk.mp3", "rb"), language="he")
print(r.text)
```
`model="whisper-1"` means the server's default model.

For recordings longer than ~30 minutes mode A is more convenient: the HTTP request stays open for the whole transcription,
and a client or proxy may drop the connection on a timeout.

## 8. API
> All endpoints and their parameters.

**`POST /v1/local/transcribe`** — mode A, JSON body:

| Field | Type | Default |
|---|---|---|
| `path` | path to a file or folder on the server | required |
| `language` | `ru` / `en` / `he` / … or `multi` (section 9) | auto |
| `model` | model name | `WHISPER_MODEL` |
| `formats` | `"md,srt"`, `"all"`, any of md/txt/srt/vtt/json | `DEFAULT_FORMATS` (`md,srt`) |
| `task` | `transcribe` / `translate` (into English) | `transcribe` |
| `prompt` | a "previous text" hint (section 17) | from `whisper_prompt.txt`, if present |
| `hotwords` | a list of terms for every window (section 17) | from `whisper_hotwords.txt`, if present |
| `vad_filter` | bool, cut silence | `true` |
| `output_dir` | result folder | the source folder |
| `overwrite` | bool | `false` |
| `recursive` | bool, for a folder — with subfolders | `false` |
| `skip_existing` | bool, skip files with finished results | `true` for a folder, `false` for a file |
| `batched` | bool, batched mode: 3–4× faster, chunks recognised independently (section 11) | `false` |
| `summary` | bool, also write a bullet summary with the local model (section 19) | `false` |
| `wait` | bool, wait for completion in the same request | `false` |

Response: `{jobs: [...], skipped: [paths]}`. A file gives one job, a folder a job per file.
Job: `{id, path, status: queued|running|done|error|stopped, progress, outputs[], language, duration, error, created, started, finished, ...}`.
Jobs run in order, one at a time.

**`GET /v1/jobs/{id}`** — job status. **`GET /v1/jobs`** — all jobs, newest first (saved in `STATE_FILE`
and surviving a restart, section 4). Fields `batched`, `resumed` (how many times the job continued after a restart) and `reruns` (how many times it was run again by hand).

**`DELETE /v1/jobs/{id}[?files=true]`** — remove a job from the list (on the web page — the ✕ button on any job, with a confirmation
dialog: "Delete with result files" / "Remove from list only" / "Cancel"). A queued job is taken off and will not start;
a running one is stopped and removed after the stop (response `pending: true`). Without `files=true` the result files stay on
disk; with it all results of the job are deleted (including summaries, partial files, the previous result of a ↻ rerun,
a link's zip with its folder and files; the folder is deleted only if nothing else is left in it — other files and day folders are not touched). The source is never deleted, nor are files another job refers to. A running job no longer gets `409`: "Remove from list only" stops it too. If a client waited for the job with `wait=true`,
it gets it with the status `removed`.

**`POST /v1/jobs/{id}/stop`** — stop a job (on the web page — the ■ button). Queued — at once; a running one stops
after the current recognition fragment (usually seconds; a link audio download is aborted at once, a video info request — when the site answers;
the model is not loaded meanwhile), then the model is unloaded from VRAM. Status `stopped`, no results for the current file.
A stopped job stays in the list (also after a server restart), does not continue by itself and is not pruned.
For a finished, failed or already stopped job — `409`.

**`POST /v1/jobs/{id}/rerun`** — run again a stopped or failed job (▶ button, continues where it stopped) or a finished one (↻ button next to ✕, starts over; the previous result stays on disk until the new run succeeds and is then deleted; if the rerun is stopped or fails, the previous result is intact), at the end of the queue.
A file or a single link is transcribed again; a folder or playlist link continues with the next unfinished file
into the same results folder (the file current at the stop starts over), the final zip has all files. Other statuses — `409`.
If other jobs are queued, after one job is stopped the next one loads the model again — to free
VRAM use "Stop all".

**`POST /v1/jobs/stop-all`** — stop everything (the "■ Stop all" button next to "Transcribe", active while there are
running or waiting jobs): queued jobs become `stopped` at once, the running one stops after the current fragment,
then the model is unloaded; if nothing was running it is unloaded at once. Response: `{stopped: [queued ids], stopping: [running],
unloaded: [unloaded models]}`. Each job can then be run again (▶, `rerun`).

**`POST /v1/audio/transcriptions`** — mode B, multipart: `file` (required), `model`, `language`, `prompt`,
`response_format` (`json` / `text` / `md` / `srt` / `vtt` / `verbose_json`), `hotwords`, `temperature`, `task`, `vad_filter`, `batched`.

**`GET /`** — the upload and job list web page.
**`POST /v1/upload`** — multipart: `files` (one or more), `language`, `formats`, `model`, `prompt`, `hotwords`, `batched`, `summary`.
Saves into `INBOX_DIR\<date>\` and queues jobs; response `{jobs: [...]}`. A same-named file is not overwritten:
`_HHMMSS` is added to the name, then `_2`, `_3`… (also for several same-named files in one request).
**`POST /v1/summary/md`** — summary from a ready `.md`, without transcription (section 19). multipart: `files` (only
`*.md`, up to 10 MB each), `summary_lang` (`ru` / `en` — the summary language; `auto`, the default, — the `language:` line of the `.md` header, otherwise `en`). Response `{jobs: [...]}`,
jobs `kind: "md"`; 400 — not `.md`, empty, not UTF-8 or over 10 MB (files of this request are deleted, no jobs are queued),
401 — wrong key, 422 — no files.
**`POST /v1/url/transcribe`** — mode C (by link), JSON: `url` + the same `language`/`model`/`formats`/`task`/`prompt`/`hotwords`/`vad_filter`/`batched`/`summary`/`wait`; section 18.
**`GET /v1/jobs/{id}/result?fmt=md`** — download a finished job's result (`md`/`srt`/`txt`/`vtt`/`json`, for link folders and playlists — `zip`; `summary=1` — the summary);
with `API_KEY` — the `Authorization` header or the `&key=<key>` parameter (for browser links).

**`GET /health`** — server and model state.
**`POST /unload`** (`?model=name` — optional) — unload idle models now.

If `API_KEY` is set, every endpoint except `/health` needs the header `Authorization: Bearer <key>`.

## 9. Models and languages
> Which model to choose for ru/en/he, language auto-detection, hints.

| Model | VRAM (fp16) | Speed | When to use |
|---|---|---|---|
| `large-v3` | ~4–5 GB | baseline | default, best quality on ru/en/he |
| `large-v3-turbo` | ~2–3 GB | ~3× faster | ru/en when speed matters; Hebrew is noticeably worse |
| `ivrit-ai/whisper-large-v3-turbo-ct2` | ~2–3 GB | fast | Hebrew: noticeably better than the standard models |

A model is downloaded into `models\` on the first request. Different models load and unload independently.

Three language modes (`-Language` / the `language` field):

| Value | How it works | When |
|---|---|---|
| not set (auto) | the language is detected from the start of the recording among `LANGUAGES` and **fixed for the whole file** | a recording in one language, not known in advance |
| `ru` / `en` / `he` | the language is set explicitly for the whole file | a recording in one known language; terms in another language — via `hotwords` |
| `multi` | the language is detected again for every ~30-second window (`multilingual=True`) | the recording has talks or questions in different languages |

The risk of a fixed language on a mixed recording: speech in another language may come out **translated** into the given
language (smooth text, but not what was said), transliterated or as garbage. If a recording may contain talks
in another language, use `multi`.

`multi` limits: a language switch inside a 30-second window is missed; detection runs over all ~100 Whisper languages
(Russian is sometimes detected as Ukrainian/Bulgarian); quality is slightly lower than with a set language.

In `.md` the language of each paragraph is detected by alphabet (Cyrillic → `ru`, Latin → `en`, Hebrew → `he`):
paragraphs not in the main language are tagged `[en]` / `[he]` / `[ru]`, a language switch starts a new paragraph,
the header has `languages: ru 70%, en 30%`. In `json` every segment has a `lang` field. The tag comes from the
alphabet, so English speech mistakenly written in Cyrillic or translated is tagged `ru`.

Hints for terms and names (`prompt`, `hotwords`, glossary files) — section 17.

## 10. Memory and model unloading
> How lazy loading works, the idle timeout, manual unload, saving VRAM.

- A model is loaded on the first request to it (10–30 s from disk; on the very first run it is downloaded too).
- Every 30 s the server checks for idleness. If a model was not used for `IDLE_TIMEOUT` seconds and there are no
  active requests, it is unloaded and the VRAM is freed (checked on an RTX 3090: about 0.7 GB stays after unload).
- When the last job of the queue is done the model is unloaded at once (`UNLOAD_AFTER_QUEUE`), so the GPU is free for other
  models; a link that waits for a YouTube block to lift does not keep it. After a direct request (`/v1/audio/transcriptions`) it stays until `IDLE_TIMEOUT`.
- A model is never unloaded during a transcription, even one that lasts for hours.
- Manual unload: `curl.exe -X POST http://localhost:9000/unload`.
- Not enough VRAM: `COMPUTE_TYPE=int8_float16` or the `large-v3-turbo` model.
- RAM: the audio is decoded whole, about 230 MB per hour of recording.

## 11. Long recordings
> Advice for recordings of several hours: mode A, processing time, progress.

- Use mode A (`transcribe.ps1` or `transcribe.bat`): a progress bar, the result goes straight to disk, no HTTP timeouts.
- Rough guide on a GPU with `large-v3`: an hour of audio takes about 3–10 minutes, depending on the card.
- Progress is also written to `whisper.log` every 10%.
- `vad_filter` (on by default) cuts pauses: faster and fewer "hallucinations" on silence.
- Several files are queued and processed one by one.

**Batched mode** (`batched=true`; on the web page — the "Mode" field, "batched"). The recording is cut at pauses into chunks of up to 30 s,
the GPU recognises `BATCH_SIZE` (16) chunks at once. Timecodes inside chunks are kept (`without_timestamps=False`),
so SRT is not coarsened. If VRAM runs out, the file is transcribed in sequential mode automatically (a log line).
The job mode is logged: `mode=batched x16` / `mode=sequential`.

Measured 2026-11-29 (per file) and 2026-11-30 (batched), RTX 3090 (24 GB), `large-v3`, float16, `beam_size=5`; the same recording of 2 h 38 min, Russian speech; time by the job timer (includes audio decoding):

| | Per file | Batched (x16) |
|---|---|---|
| Time | 19.3 min (1156 s), 8× faster than real time | 5.6 min (336 s), 28× faster than real time — **3.4× faster** |
| Words | 18,766 | 18,211 (−3%) |
| Word match | — | 91% |
| Full stops (sentence ends) | 2,300 | 1,519 |

A batch of 76 videos per file: 116 h of audio in 10.3 h (about 11× real time).

The price of speed:
- **pieces of phrases drop out** — e.g. "…somewhere around 20, maybe 20–30 percent, right, and the other 70 percent
  of the audience they don't…" became "…somewhere around they don't…" (translated from the Russian original); the gaps are few, but numbers and details get lost;
- **longer sentences**: a third fewer full stops, the text is more continuous;
- chunks are recognised independently, without the previous text — terms at the joins are less consistent (the `hotwords`/`prompt` glossary
  applies to every chunk); no second pass with another temperature on loops — the mandatory pause filter protects against
  "hallucinations" on silence. Repeats like "yes-yes-yes" in the measurement were real speech;
- VRAM: no shortage in the measurement; peak use measured later at about 10.6 GB for 16 chunks (40 min of audio).

What to choose: **per file** — lectures and recordings that will be analysed or summarised later; **batched** — to quickly
see what a recording is about, drafts, large volumes (the batch of 76 videos would take about 3 h instead of 10.3 h).

## 12. Troubleshooting
> Typical errors and what to do.

| Symptom | Cause / fix |
|---|---|
| `Device=cpu` in the log although there is an NVIDIA card | `nvidia-cublas-cu12` / `nvidia-cudnn-cu12` are missing or the driver is old; check `nvidia-smi` |
| `Could not load library cudnn_ops64_9.dll` / `cublas64_12.dll` | reinstall: `pip install -U nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"` |
| `CUDA out of memory` | `COMPUTE_TYPE=int8_float16`, the `large-v3-turbo` model, close other GPU programs |
| Does not open from another device | `.\whisper_service.ps1 firewall`, the right IP (`status`), `HOST=0.0.0.0`, the PC is not asleep |
| The task does not start (`status`: last result is neither 0x0 nor 0x41301) | `.\whisper_service.ps1 log`; run `start_whisper.bat` and read the error in the console; after a Windows password change — `install` again |
| `Some server processes are still running` | `Stop-Process -Name python -Force` (careful: it stops every python) |
| `404 Path not found on server` (mode A) | the path must exist on the server disk, not the client's |
| `403 Path is outside ALLOWED_ROOTS` | add the folder to `ALLOWED_ROOTS` |
| `401 Invalid API key` | pass the key: `-ApiKey` or `$env:WHISPER_API_KEY` |
| Garbled text in the console | read the result in the file; in the console — `chcp 65001` |
| Repeating text on silence | keep `vad_filter` on, set `language` |
| `open() got an unexpected keyword argument 'metadata_errors'` | faster-whisper and PyAV 14+ are incompatible; the server works around it through ffmpeg — check that `ffmpeg -version` works and restart the server |
| The first request takes very long | the model is being downloaded (~1.5–3 GB), once |

Log: `C:\Projects\whisper-server\whisper.log` or `.\whisper_service.ps1 log`. State: `.\whisper_service.ps1 status`.

## 13. Security
> What is open on the network and how to restrict it.

- By default the server is open to everyone on the local network and in Tailscale without a password (the firewall rule from `whisper_service.ps1 firewall`).
- Mode A reads any files and writes next to them. Restrict it with `ALLOWED_ROOTS`, e.g. `D:\;E:\Audio`.
- For access from outside (VPN, Tailscale, port forwarding) always set `API_KEY`. Better not to expose the port to the internet directly.
- Mode C (by link) makes the server fetch any http(s) address, including local network addresses. One more reason
  not to open the server beyond home without `API_KEY`.

## 14. The .md format for analysis
> Structure of a markdown transcript: frontmatter, block index by lines, paragraphs with timecodes.

Example (`2026_11_22_15_44_13.md`; the header labels are written in Russian by the server):
```markdown
---
source: 2026_11_22_15_44_13.mp3
source_path: D:\Recordings\Conference\2026_11_22_15_44_13.mp3
transcribed: 2026-11-28T20:40:12
duration: 03:02:11
language: ru
model: large-v3
task: transcribe
---

# Транскрипция: 2026_11_22_15_44_13

<!-- INDEX:START -->
## Индекс
| Строки | Время |
|---|---|
| 25–57 | 00:00:00–00:10:00 |
| 58–90 | 00:10:00–00:20:00 |
...
<!-- INDEX:END -->

## 00:00:00–00:10:00

**[00:00:03]** Paragraph text...
```
- **Frontmatter** — metadata: read from the first ~10 lines, good for cataloguing (Obsidian etc.).
- **Index** (`Индекс`: lines / time) — a row per `MD_BLOCK_MINUTES`-minute block. An AI reads the index, then only the needed
  line range (e.g. "what was said at minute 40" → the 00:40–00:50 block).
- **Paragraphs** — phrases are joined, a new paragraph after a pause > `MD_PARAGRAPH_GAP` s or every `MD_PARAGRAPH_MAX` s;
  every paragraph has its start timecode. Exact timecodes of each phrase are in `.srt`.
- Speakers are not marked: Whisper cannot do diarisation (who speaks).

## 15. Alternatives: whisper.cpp
> A lighter server than the Python one, and what it would lack.

whisper.cpp is a C++ implementation of Whisper that ships `whisper-server.exe` (an HTTP server, `POST /inference`).
Pros: a single binary without Python, fewer dependencies, GGML models (including quantised q5/q8 — less VRAM).
Cons compared to this server:
- the model is loaded at start and stays in memory — no lazy loading or idle unload
  (only an external script that starts/kills the process could do it);
- one model per process;
- no job queue, no "folder → results next to it" mode, no `.md` format with an index — all of that would have to be written separately;
- mp3/m4a need ffmpeg (`--convert`), the native format is 16 kHz WAV.

Conclusion: the "weight" of the Python server is mostly the model (2–5 GB VRAM); the server itself when idle
takes ~200–400 MB RAM and 0 VRAM. For "load on demand + unload after 30 min" the Python version is simpler.
whisper.cpp makes sense if Python is not wanted on the machine or for weak hardware with quantised models.

## 16. Burn-in — first start step by step
> A checklist to verify the server from scratch: dependencies, GPU, a short file, a folder, a long recording, network, autostart.

1. Files in `C:\Projects\whisper-server\`, dependencies installed (section 2), the GPU check prints `1` and `float16`.
2. Start in a console: `python whisper_server.py`. The output shows `Device=cuda compute=float16`.
3. In a second window: `curl.exe http://localhost:9000/health` → `"status":"ok"`, `"device":"cuda"`.
4. A test folder, e.g. `D:\whisper-test\`, with 1–2 short recordings (1–3 min; Telegram voice messages will do).
5. A short file: `.\transcribe.ps1 "D:\whisper-test\short.ogg"`. The first time is slow (downloading the ~3 GB model into `models\`).
   Check: `.md` and `.srt` appeared next to it, the language was detected correctly, the text makes sense.
6. A folder: put ru, en, he recordings into `D:\whisper-test\` → `.\transcribe.ps1 "D:\whisper-test"`.
   An already processed file must be skipped; languages detected correctly.
7. Hebrew: compare `large-v3` and `-Model ivrit-ai/whisper-large-v3-turbo-ct2` on one recording, with `-OutputDir` into different folders.
8. A long recording: run a three-hour file, time it, check the `.md` (index, blocks) and `whisper.log` (progress every 10%).
9. Unload: temporarily `set IDLE_TIMEOUT=120`, start the server, send a file, after ~2.5 min `/health` → `"loaded": false`,
   and `nvidia-smi` shows the memory freed. Set it back to 1800.
10. Network: `.\whisper_service.ps1 firewall`, from a laptop `http://<IP>:9000/health`, then `transcribe.ps1 ... -Upload -Server http://<IP>:9000` (section 5).
11. Stop the console server (Ctrl+C), `.\whisper_service.ps1 install` and `start` (section 4), reboot the PC, after 1–2 min `status`.
12. Optionally: `ALLOWED_ROOTS` and `API_KEY` in `whisper.env` (section 13).

## 17. Hints: prompt, hotwords, glossaries
> How to tell Whisper about terms and names: parameters, glossary files in folders, limits.

Whisper **does not follow instructions** ("recognise the terms correctly" will not work). A hint is text
the model treats as "said earlier", and it adapts vocabulary, spelling and style to it.

| Mechanism | How it works | What for |
|---|---|---|
| `prompt` (`initial_prompt`) | context before the recording; strongest at the start, fades gradually | topic, style, punctuation, key names |
| `hotwords` | a word list mixed into every 30-second window | terms throughout a long recording |

How to write them:
- in the recording's language; terms spelled the way you want them in the result (`Claude`, `RAG`, `Tel Aviv`);
- `prompt` — 1–3 natural sentences with punctuation: `A talk at the AI in Action meetup about Claude agents, RAG and MCP.`
- `hotwords` — comma-separated, 10–30 words: `Claude, Anthropic, LLM, RAG, MCP, Astra, embeddings, fine-tuning`;
- a limit of ~220 tokens for both together; long or irrelevant hints cause hallucinations
  (the model inserts the hint text into the result) — if that happens, shorten the hint.

Where to set them (priority from top to bottom):
1. A request parameter: `.\transcribe.ps1 "D:\rec" -Hotwords "Claude, LLM, RAG" -Prompt "A talk about AI agents."`
2. Glossary files `whisper_prompt.txt` and `whisper_hotwords.txt` (UTF-8). They are looked up in the audio file's folder,
   then up the tree, but not above the folder given in the request. For a single file — only its folder.
   So a glossary is placed once per project: `D:\...\Conference\whisper_hotwords.txt` applies
   to all subfolders when running `.\transcribe.ps1 "D:\...\Conference" -Recursive`.
   The file names can be changed with the `PROMPT_FILE` and `HOTWORDS_FILE` variables.

Which hints were applied is visible in the `.md` header (`prompt:`, `hotwords:` — the file path or `request`)
and in the job (`prompt_source`, `hotwords_source`).

Fixing terms after recognition, marking speakers, summaries — that is a job for an LLM that
processes the finished `.md`, not for Whisper (see section 19 for summaries).

## 18. Mode C — transcription by link
> YouTube and other sites, playlists, Google Drive and Yandex Disk (files and folders with subfolders); video is not saved; a zip with the folder structure.

What is accepted (one or several links, one per line):

| Link | How it is processed |
|---|---|
| YouTube, VK, Rutube and anything yt-dlp knows; a direct link to mp3/mp4 | yt-dlp takes **only the audio track** (`YTDLP_FORMAT=bestaudio/best`) |
| Playlist / channel | every video is a separate file; nested playlists → subfolders |
| Google Drive: a file (`/file/d/…`, `open?id=`, `uc?id=`) | video: the audio track from Drive transcodes; if there is none — the original file as a stream |
| Google Drive: a folder (`/drive/folders/…`) | all subfolders are walked, audio/video files are taken |
| Yandex Disk: a file or folder (`disk.yandex.ru/d/…`, `/i/…`, `yadi.sk`, `disk.360.yandex.ru`), or a subfolder or file inside a shared folder (`…/d/<key>/Folder/Sub`) | the public Disk API, all subfolders are walked |

Files and folders on cloud drives must be shared with "anyone with the link". Private resources and sites
that need an account login are not supported.

**Media is never written to disk.** The stream goes straight into ffmpeg (by URL or through a pipe from yt-dlp), the audio
is decoded into memory (16 kHz mono, ~230 MB RAM per hour of recording). The whole file still crosses the network
if the site does not serve audio separately (Yandex Disk, the Google Drive original).

**Result** (formats as chosen on the page or in `formats`), in the storage `INBOX_DIR\<date>\`:
- one video → files `<title>.md`, `.srt`, … right in the day folder; download links in the job list;
- more than one file → a folder `<folder/playlist title>\` with the same subfolder structure as the source
  and a **zip** next to it (`<title>.zip`), a `zip` link in the job list. Inside the zip the same folder structure,
  the video extension replaced by the format's (`Lectures/Day 1/Talk.mp4` → `Lectures/Day 1/Talk.md`).
- if some files failed, the rest still go into the zip, with the list of errors in `_errors.txt` inside.

Storage (`INBOX_DIR`): `D:\Storage\Whisper` by default; if there is no drive D: or it is not writable — `inbox\`
next to the server. Web page uploads and mode B temp files (`_tmp\`, deleted at once) go there too.
The actual path is the `storage` field in `/health` and the `storage=` line in the log at start.

How to run it:
- the web page `http://<IP>:9000/` — the "…or links" field, then "Transcribe". The job stage
  ("downloading audio: 3/12 …", "transcribing: …") and the total percentage are shown in the job list;
- the API:
```powershell
$b = '{"url": "https://disk.yandex.ru/d/XXXX", "formats": "md,srt", "language": "ru"}'
Invoke-RestMethod -Method Post http://localhost:9000/v1/url/transcribe -ContentType "application/json; charset=utf-8" -Body ([Text.Encoding]::UTF8.GetBytes($b))
```
Fields: `url` (one or several separated by newlines — a job per link), `language`, `model`, `formats`,
`task`, `prompt`, `hotwords`, `vad_filter`, `batched`, `summary`, `wait`. Response `{jobs: [...]}`. A job additionally has `kind: "url"`,
`title`, `stage`, `items_total`, `items_done`, `errors[]`. Download: `GET /v1/jobs/{id}/result?fmt=zip` (or `md`, `srt`, … for one video).

Limits and settings:
- `URL_MAX_ITEMS` (500) — max files per link; more — the job fails.
- Link jobs share the queue with mode A and web uploads; one at a time.
- YouTube needs a JS engine for yt-dlp: `yt-dlp-ejs` and `deno` are installed. When YouTube changes something and
  downloads break — `pip install -U yt-dlp yt-dlp-ejs`.
- Google Drive: the folder list comes from the `embeddedfolderview` page (no API key). The internal Drive API
  yt-dlp uses for folders answered HTTP 400 as of 2026-11-29.
- During a download the job stage shows a growing time (`· 3:20`). "Recent stream (slow)" — the broadcast is over, but YouTube
  has not assembled the recording yet and serves it in small chunks: an hour of audio ≈ 6–7 min.
- Yandex Disk download links live for a limited time, so they are fetched again before each file.
- Lost connection — `URL_RETRIES` retries; a restart or power loss — the job continues from the file
  where it stopped, into the same results folder (section 4).
- **YouTube: "Sign in to confirm you're not a bot"** — the IP is blocked. The job goes back to the queue and is retried
  after `YT_BLOCK_DELAYS`; other jobs go on. ▶ — retry now, ■ — do not wait. A playlist continues from the same video.
  To get past the block, connect cookies (used only when blocked; success is not guaranteed,
  YouTube may restrict the account — use a spare one, in a separate Chrome profile **on the server PC**):
  1. sign in to youtube.com in that profile; 2. `chrome://extensions` → "Developer mode";
  3. "Load unpacked" → the folder `C:\Projects\whisper-server\chrome-extension`.
  The `OK` badge on the icon — cookies sent, `!` — not signed in to YouTube or the server is unreachable (see the tooltip);
  click the icon to send now. They refresh by themselves while that profile is open. Check: `youtube_cookies` in `/health`.
  Start Chrome with this profile at Windows logon and once a day:
  `.\chrome_cookies_task.ps1 install -ProfileDir "Profile 1"` (the profile folder name is in `chrome://version`).
  The extension expects port 9000; for another `PORT` change it in `background.js` and `manifest.json`.
  API: `POST /v1/cookies` — only from this PC and from this extension, no `API_KEY` needed; 403 — a foreign request,
  422 — not signed in to YouTube. A waiting job has `status: "queued"` and `retry_at` (Unix time); `wait=true` during a block
  returns it in that state without waiting for the result.
  `cookies.txt` gives access to the account: never copy or publish it.

## 19. Summaries and page language
> The "Summary" button: transcribe and write a bullet summary with the local model (llama-server, qwen-text); the EN/RU switch.

**The "Summary" button** (right of "Transcribe", before "■ Stop all") does the same as "Transcribe" and, after
each file is transcribed, sends its `.md` to the local text model. The result is `summary_<name>.<format>` next to the
transcript; the job row has a "summary" link (to the .md, .txt or .json). The formats are the ones chosen at launch:
`md` and `txt` — the summary text, `json` — `{source, language, summary}`; `srt`/`vtt` have no summary (if only those
are chosen, `.md` is written). The model always gets the transcript as `.md`. For a folder or playlist each file's
summary is in the zip next to its transcript. **Summary language** — the list next to the "Summary" button: "as recorded", RU or EN, whatever the language of the transcript. Until it is changed it follows the page language; the choice is remembered in the browser. "As recorded" is the language Whisper detected (the recording's main language), any; if the recording has several languages, the main one by duration is used and parts in other languages go into the summary translated. The actual language is shown in the job's `summary_lang`.

Contents: "About" (2–4 sentences), topic sections `##` with all points in order and timecodes, terms,
conclusions and tasks. Under each heading there is a `> ` line saying what the section is about. At the top of the `.md` the code puts an **index**: section (a link for
VS Code and GitHub), line numbers, about, a link for Obsidian (`[[#...]]`). An AI only needs to read the index and the needed
lines. Fewer than two sections — no index; `txt` and `json` have none.
A long transcript (more than `SUMMARY_CHUNK_CHARS` or the model context) is split into parts by paragraphs. The code joins
the parts' sections, the last request writes only the shared parts ("About", terms, conclusions). `LLM_MAX_TOKENS` limits one
answer, not the whole summary: if an answer is cut off, the part is halved and redone (up to 3 times).

**Progress of a job with a summary** is split in half: transcription 0–50%, summary 50–100% (for a folder or
playlist link with the md format all files are transcribed first, 0–50%, then all summaries, 50–100%; without md — halves
inside each file's share). Within the summary the share is split between requests (parts + merge), and within a request
it grows with the number of received tokens relative to a typical answer length (`SUMMARY_EXPECTED_TOKENS`, 2000) and
stays below 95% of the request's share until the answer is complete.

**The model** (details in `whisper-summary-profile.md`): llama-server at `LLM_URL` (`http://127.0.0.1:8080`), profile
`qwen-text`. Before a summary the server checks `/v1/models`: `qwen-text` — request at once; nothing — runs
`LLM_START_SCRIPT`; `qwen-vision` (from `LLM_SWITCHABLE`) — stops it if it is not processing anything right now
(`/slots`) and starts the text one; another profile (e.g. `qwen-coder`) or a busy vision — left alone, the transcript
is ready, the job row says "summary not made: …" (for a folder — in `_errors.txt` in the zip). For a single file Whisper and
the text model (some layers in RAM, `-CpuMoeLayers 6` by the script's default) fit into 24 GB together.

**A batch with summaries** (several files or a folder/playlist link, md format requested): all files are transcribed first,
then Whisper is unloaded, the text model is restarted fully on the GPU (`LLM_BATCH_ARGS`, by default
`-CpuMoeLayers 0`: ~20.5 GB, summaries about 1.4× faster) and the summaries are made one by one. For folder files
the job goes back to the queue after transcription with the status "queued" and the label "transcript ready, summary
after the other files" (the `summary_deferred` field; the transcript is already on disk); after a service restart such jobs
go after the others. Before the next transcription the model that occupies the whole GPU is unloaded; if another client
is using it, Whisper waits up to `LLM_TIMEOUT`. An empty `LLM_BATCH_ARGS` — the model is not restarted.

**A shared server.** When llama-server answers under several names (`--alias a,b,c`) and one of them is `LLM_MODEL`, it is
used as it is: never stopped, never restarted for a batch.

**Unloading the text model** (`LLM_STOP_SCRIPT`, only `qwen-text` and only if nobody uses it — neither our
request nor another client per `/slots`): right after a job with a summary if no more jobs with summaries are queued
(a batch — after the last file); on a job stop (■) and "Stop all" — together with Whisper. A stop during
a summary aborts the generation.

API: `summary` (bool) in `POST /v1/url/transcribe`, `POST /v1/local/transcribe` and
`POST /v1/upload`, `summary_lang`: `ru` / `en` or `auto` (default, as recorded; other values count as `auto`); the job has `summary_outputs[]` and `summary_error`; download — `GET /v1/jobs/{id}/result?summary=1&fmt=md`.

**Summary from a ready .md** (page: choose `.md` files in the "Files" field and press "Summary"; "Transcribe" for `.md` only
suggests pressing "Summary"; API — `POST /v1/summary/md`). The file is saved into `INBOX_DIR\<date>\`, and
`summary_<name>.md` is written next to it; Whisper is not loaded. The summary language is the one chosen next to the "Summary" button; with "as recorded" it comes from the `language:` line in the `.md` header (the server writes it into its
transcripts), otherwise English. Several `.md` files at once form a batch: Whisper is unloaded, the text model goes fully on the GPU
(as for a batch of recordings). The job shows in the list like any other (`kind: "md"`, no language or duration): stop, "Stop
all", "Run again" (the summary again) and resuming after a restart work the same way; a summary error is a job
error. "Delete with result files" deletes the summary, the uploaded `.md` stays. Download — `GET /v1/jobs/{id}/result?summary=1&fmt=md`
(without `summary=1` — 404: the job has no transcript).

Settings (`whisper.env`): `LLM_URL`, `LLM_MODEL` (`qwen-text`), `LLM_SWITCHABLE` (`qwen-vision`),
`LLAMA_HOME` (`C:\Projects\llama`, the llama.cpp folder with `scripts\`; read at start: restart the server after changing it), `LLM_START_SCRIPT`, `LLM_STOP_SCRIPT`, `LLM_TIMEOUT` (600 s), `LLM_MAX_TOKENS` (4096), `SUMMARY_CHUNK_CHARS` (60000),
`LLM_BATCH_ARGS` (`-CpuMoeLayers 0`; `LLM_START_SCRIPT` arguments for a batch summary, empty — do not restart).

**Page language.** The EN/RU switch in the header, English by default; the choice is remembered in the browser
(`localStorage.whisperLang`). There is one page: switching redraws labels, tooltips and job rows;
job stages from the server are translated by the start of the line; error texts (including `summary_error`) come
from the server in Russian, as is.

Limits: if `/slots` does not answer, the busy state is treated as unknown — another profile is not stopped and
the text model is not unloaded.

## 20. Developer tools
> Index rebuild, stale doc references, review quote checks, tests.

The doc scripts come from the `dev-workflow` plugin (https://github.com/Urazov-dev/dev-workflow), not from this repo; `<scripts>` below is the plugin's scripts folder, `C:/Users/<user>/.claude/plugins/cache/dev-workflow/dev-workflow/<version>/scripts` (the plugin names it at session start). The command in the index header above is written by the plugin script itself and assumes that folder.

- `python "<scripts>/update_manual_index.py" MANUAL.md` — rebuilds the line index at the top of a `.md` from its `## ` headings and the `> ` line under each; run after every edit of the manual (the plugin's hook does it after Claude edits a `.md` with INDEX markers).
- `python "<scripts>/check_doc_refs.py" --root .` — finds names in backticks in `MANUAL.md` / `README.md` (and `PROJECT_CONTEXT.md` if present) that look like code (files, `snake_case`, `UPPER_CASE`, `CamelCase`, `name()`) but no longer exist in the repo. JSON output, exit code 1 if something is missing. History can be excluded with `<!-- docrefs:off -->` … `<!-- docrefs:on -->`; external names go into `.docrefs-ignore`.
- `python "<scripts>/verify_quotes.py" REVIEW.md --root .` — checks that every review finding carries `Quote: <path> | <verbatim code line>` and that the line really is in the file. JSON output with a hint (closest line) on a miss.
- Tests (offline, no GPU or network): `$env:PYTHONIOENCODING='utf-8'; python -m pytest -q tests`.
- Lint and format: `python -m ruff check .` and `python -m ruff format --check .` (settings in `pyproject.toml`); `pip install -r requirements-test.txt` installs what tests and lint need. CI (`.github/workflows/ci.yml`) runs all three on pull requests and on `main`.
