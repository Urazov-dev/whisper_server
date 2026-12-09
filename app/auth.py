"""Проверка API-ключа запроса (заголовок Authorization: Bearer <API_KEY>).

Главное: check_auth(authorization) — 401, если ключ задан в настройках и не совпал; без ключа пускает всех.
Зависимости: app.config (API_KEY читается при каждом вызове — подмена в тестах действует).
Используют: app.api и роутеры app.routes.*; отдельный модуль, чтобы роутеры не импортировали app.api
(циклический импорт: app.api подключает роутеры).
"""
from fastapi import HTTPException

from app import config


def check_auth(authorization):
    if config.API_KEY and authorization != f"Bearer {config.API_KEY}":
        raise HTTPException(401, "Invalid API key")
