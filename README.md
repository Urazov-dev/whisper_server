# Whisper Server

Локальный сервер распознавания речи для Windows-ПК с видеокартой NVIDIA: [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (Whisper large-v3 на CTranslate2) + FastAPI.
Распознаёт аудио и видео с диска, загруженные через браузер или по ссылке (YouTube, Google Drive, Яндекс Диск) и сохраняет текст в Markdown и субтитры.

*Local speech-to-text server (faster-whisper + FastAPI) for a Windows PC with an NVIDIA GPU: files on disk, browser uploads, links (YouTube, Google Drive, Yandex Disk); Markdown and SRT output; OpenAI-compatible API.*

## Возможности

- **Три способа отдать запись:**
  - **A — файл или папка на диске сервера.** Результат появляется рядом с каждым исходником, уже готовые файлы пропускаются. Для длинных записей и пакетов.
  - **B — загрузка по HTTP.** Веб-страница или OpenAI-совместимый `POST /v1/audio/transcriptions`.
  - **C — по ссылке.** YouTube и ещё ~1800 сайтов через yt-dlp, плейлисты, публичные файлы и папки (с подпапками) Google Drive и Яндекс Диска. Видео не сохраняется: звук идёт потоком прямо в распознавание. Папка или плейлист → один zip с той же структурой папок.
- **Веб-страница** `http://<IP>:9000/`: загрузка нескольких файлов с прогрессом, поле для ссылок, список задач со ссылками на результаты, в заголовке — индикатор очереди: зелёная точка и номер файла, например `2/76`.
- **Форматы:** `md` (для чтения и анализа: индекс 10-минутных блоков, абзацы с таймкодами, метки языка), `srt`, `vtt`, `txt`, `json`.
- **Языки:** русский, английский, иврит; автоопределение или режим `multi` для записей, где языки смешаны.
- **Подсказки:** термины и имена через `hotwords` / `prompt` или файлы-глоссарии `whisper_hotwords.txt` / `whisper_prompt.txt` в папке с записями.
- **Два режима скорости:** пофайлово (точнее) или пакетно (batched inference, в 3–4 раза быстрее) — переключатель на странице или `batched: true` в API.
- **Отказоустойчивость:** очередь сохраняется на диск и продолжается после перезапуска или отключения питания; при обрыве связи скачивание по ссылке повторяется.
- **Бережёт видеопамять:** модель грузится при первом запросе и выгружается после 30 минут простоя (`POST /unload` — сразу).
- **Работает как служба:** задача Планировщика Windows, старт вместе с ПК без входа в систему; доступ из домашней сети и через Tailscale.

## Быстрый старт

Нужно: Windows 10/11, Python 3.9–3.13, видеокарта NVIDIA с драйвером для CUDA 12 (без неё — на CPU, медленно), ffmpeg в PATH (для ссылок обязателен; для файлов без него декодирует PyAV).

```powershell
git clone https://github.com/Urazov-dev/whisper_server.git C:\Projects\whisper-server
cd C:\Projects\whisper-server
pip install faster-whisper fastapi "uvicorn[standard]" python-multipart
pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"
pip install requests yt-dlp yt-dlp-ejs        # для ссылок
winget install DenoLand.Deno                  # нужен yt-dlp для YouTube
copy whisper.env.example whisper.env          # по желанию: без файла работают значения по умолчанию

# PowerShell от администратора: служба + firewall + запуск
Get-ChildItem *.ps1 | Unblock-File
.\whisper_service.ps1 install              # спросит пароль Windows (запуск без входа); без пароля: install -S4U
.\whisper_service.ps1 firewall
.\whisper_service.ps1 start
.\whisper_service.ps1 status                  # покажет адрес вида http://192.168.x.x:9000/
```

Подробности установки и настройки — разделы 2–5 [MANUAL.md](MANUAL.md). Для проверки без службы: `start_whisper.bat`. Первый запрос скачает модель (~3 ГБ) в `models\`.

## Как пользоваться

**Из браузера** (с ПК, ноутбука, телефона): открыть `http://<IP>:9000/`, выбрать файлы или вставить ссылки, нажать «Распознать». Результаты скачиваются из списка задач.

**Файл или папка на сервере:** перетащить файл или папку на `transcribe.bat`, или:
```powershell
.\transcribe.ps1 "D:\Записи\Лекция.mp3"
.\transcribe.ps1 "D:\Записи" -Recursive -Language multi
```

**По ссылке через API:**
```powershell
$b = '{"url": "https://disk.yandex.ru/d/XXXX", "formats": "md,srt"}'
Invoke-RestMethod -Method Post -Uri http://<IP>:9000/v1/url/transcribe -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($b))
```

**Как OpenAI API** (в PowerShell именно `curl.exe`: просто `curl` там — другая команда):
```powershell
curl.exe http://<IP>:9000/v1/audio/transcriptions -F file=@meeting.m4a -F response_format=srt -o meeting.srt
```

Все эндпоинты: `GET /docs` на сервере или раздел 8 [MANUAL.md](MANUAL.md).

## Управление

```powershell
.\whisper_service.ps1 status | start | stop | restart | log | uninstall
```
Очередь хранится на диске: после перезапуска, сбоя или отключения питания сервер сам продолжит незаконченные задачи (папка по ссылке — со следующего файла), ссылки на готовые результаты сохраняются.
Настройки — `whisper.env` (полный список в разделе 3 MANUAL.md), после правки — `restart`.
Результаты загрузок и ссылок — `D:\Storage\Whisper\<дата>\`, без диска D: — `inbox\`.

## Документация

[MANUAL.md](MANUAL.md) — подробный мануал с индексом разделов: установка, настройки, сеть и Tailscale, режимы A/B/C, API, выбор модели и языка, формат `.md`, подсказки, диагностика, безопасность.

## Тесты

```powershell
pip install pytest
$env:PYTHONIOENCODING = 'utf-8'; python -m pytest -q tests
```
Тесты офлайн: сеть, модель и GPU не нужны. Для тестов страницы нужен Node.js, без него они пропускаются.

## Связанный проект

[ytdl_server](https://github.com/Urazov-dev/ytdl_server) — локальная страница скачивания видео (yt-dlp). Её кнопка «Распознать» отправляет скачанный файл в этот сервер.

## Лицензия

[MIT](LICENSE)
