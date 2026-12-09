"""Расширения файлов результата по формату (OUTPUT_FORMATS).

Вынесено из старого whisper_server.py, чтобы пакет app (write_summary) не импортировал
whisper_server.py и не создавал циклов. whisper_server.py импортирует тот же словарь отсюда.
Зависимостей нет. Менять состав форматов только вместе с render() и разбором formats в сервере.
"""

OUTPUT_FORMATS = {"md": ".md", "txt": ".txt", "srt": ".srt", "vtt": ".vtt", "json": ".json"}
