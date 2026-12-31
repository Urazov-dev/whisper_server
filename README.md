# Whisper Server

A local speech-to-text server for a Windows PC with an NVIDIA GPU: [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (Whisper large-v3 on CTranslate2) + FastAPI.
It transcribes audio and video from disk, uploaded through a browser or given by link (YouTube, Google Drive, Yandex Disk), and saves the text as Markdown and subtitles. Optional bullet summaries by a local LLM.

## Features

- **Three ways to hand over a recording:**
  - **A — a file or folder on the server disk.** The result appears next to each source, finished files are skipped. For long recordings and batches.
  - **B — HTTP upload.** The web page or the OpenAI-compatible `POST /v1/audio/transcriptions`.
  - **C — by link.** YouTube and ~1800 other sites via yt-dlp, playlists, public Google Drive and Yandex Disk files and folders (with subfolders). The video is never saved: the audio streams straight into recognition. A folder or playlist → one zip with the same folder structure.
- **Web page** `http://<IP>:9000/`: multi-file upload with progress, a links field, a job list with result links, a queue indicator in the header: a green dot and the file number, e.g. `2/76`. English and Russian interface.
- **Formats:** `md` (for reading and analysis: an index of 10-minute blocks, paragraphs with timecodes, language tags), `srt`, `vtt`, `txt`, `json`.
- **Languages:** Russian, English, Hebrew; auto-detection or `multi` mode for recordings with mixed languages.
- **Hints:** terms and names via `hotwords` / `prompt` or glossary files `whisper_hotwords.txt` / `whisper_prompt.txt` in the recordings folder.
- **Two speed modes:** per file (more accurate) or batched inference (3–4× faster) — a switch on the page or `batched: true` in the API.
- **Summaries:** the "Summary" button writes a bullet summary with a clickable index using a local llama-server model, in the language you pick (as recorded, Russian or English); also from a ready `.md`.
- **Fault tolerance:** the queue is saved to disk and continues after a restart or power loss; link downloads are retried on a lost connection.
- **Saves VRAM:** the model loads on the first request and unloads after 30 minutes idle (`POST /unload` — at once).
- **One model on the GPU at a time:** Whisper is unloaded before a summary, and a shared llama-server whose model is loaded and idle is stopped before a transcription (its next caller starts it again).
- **Runs as a service:** a Windows Task Scheduler task, starts with the PC without a logon; access from the home network and via Tailscale.

## Quick start

Requires: Windows 10/11, Python 3.9–3.13, an NVIDIA GPU with a CUDA 12 driver (without it — on the CPU, slowly), ffmpeg in PATH (required for links; for files PyAV decodes without it).

```powershell
git clone https://github.com/Urazov-dev/whisper_server.git C:\Projects\whisper-server
cd C:\Projects\whisper-server
pip install faster-whisper fastapi "uvicorn[standard]" python-multipart
pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"
pip install requests yt-dlp yt-dlp-ejs        # for links
winget install DenoLand.Deno                  # yt-dlp needs it for YouTube
copy whisper.env.example whisper.env          # optional: defaults work without the file

# PowerShell as administrator: service + firewall + start
Get-ChildItem *.ps1 | Unblock-File
.\whisper_service.ps1 install              # asks for the Windows password (start without logon); without a password: install -S4U
.\whisper_service.ps1 firewall
.\whisper_service.ps1 start
.\whisper_service.ps1 status                  # shows an address like http://192.168.x.x:9000/
```

Installation and settings in detail — sections 2–5 of [MANUAL.md](MANUAL.md). To try it without the service: `start_whisper.bat`. The first request downloads the model (~3 GB) into `models\`.

## Usage

**From a browser** (PC, laptop, phone): open `http://<IP>:9000/`, choose files or paste links, press "Transcribe". Download the results from the job list.

**A file or folder on the server:** drop a file or folder onto `transcribe.bat`, or:
```powershell
.\transcribe.ps1 "D:\Recordings\Lecture.mp3"
.\transcribe.ps1 "D:\Recordings" -Recursive -Language multi
```

**By link through the API:**
```powershell
$b = '{"url": "https://disk.yandex.ru/d/XXXX", "formats": "md,srt"}'
Invoke-RestMethod -Method Post -Uri http://<IP>:9000/v1/url/transcribe -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($b))
```

**As an OpenAI API** (in PowerShell use `curl.exe`: plain `curl` is a different command there):
```powershell
curl.exe http://<IP>:9000/v1/audio/transcriptions -F file=@meeting.m4a -F response_format=srt -o meeting.srt
```

All endpoints: `GET /docs` on the server or section 8 of [MANUAL.md](MANUAL.md).

## Management

```powershell
.\whisper_service.ps1 status | start | stop | restart | log | uninstall
```
The queue is stored on disk: after a restart, a crash or a power loss the server continues unfinished jobs by itself (a folder link — from the next file), links to finished results are kept.
Settings — `whisper.env` (the full list in section 3 of MANUAL.md), then `restart`.
Upload and link results — `D:\Storage\Whisper\<date>\`, without drive D: — `inbox\`.

## Documentation

[MANUAL.md](MANUAL.md) — the detailed manual with a section index: installation, settings, network and Tailscale, modes A/B/C, API, model and language choice, the `.md` format, hints, summaries, troubleshooting, security, developer tools.

## Tests

```powershell
pip install -r requirements-test.txt
python -m ruff check .
python -m ruff format --check .
$env:PYTHONIOENCODING = 'utf-8'; python -m pytest -q tests
```
The tests are offline: no network, model or GPU needed. The page tests need Node.js and are skipped without it.

## Related project

[ytdl_server](https://github.com/Urazov-dev/ytdl_server) — a local video download page (yt-dlp). Its "Transcribe" button sends the downloaded file to this server.

## License

[MIT](LICENSE)
