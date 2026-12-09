"""Исключения, общие для сервера и пакета app.

JobStopped: пользователь остановил задачу (не ошибка); его бросают и код app/jobs, и клиент
LLM (app.summary.llm), а ловит app/jobs/worker.py. YtBlocked: YouTube просит подтвердить, что это не бот.
err_text: текст ошибки без ANSI-кодов yt-dlp. Зависимостей нет (только re).
Легко сломать: JobStopped и YtBlocked должны оставаться ОДНИМИ объектами: app/jobs и whisper_server.py импортируют их
отсюда, а не определяет заново, иначе except JobStopped перестанет ловить остановку из LLM.
"""
import re


class JobStopped(Exception):
    """Пользователь остановил задачу (POST /v1/jobs/{id}/stop) — не ошибка."""


class YtBlocked(RuntimeError):
    """YouTube требует подтвердить, что запрос не от бота: ждать или обновить cookies.
    need_cookies — cookies ещё не подключены (появятся — задачу можно повторить сразу)."""

    def __init__(self, need_cookies):
        self.need_cookies = need_cookies
        super().__init__("YouTube блокирует запросы, cookies не подключены" if need_cookies else
                         "YouTube блокирует запросы, cookies не помогли: войдите в YouTube заново")


def err_text(e):
    """Текст ошибки без цветовых ANSI-кодов yt-dlp."""
    return re.sub(r"\x1b\[[0-9;]*m", "", str(e))
