"""Request API key check (header Authorization: Bearer <API_KEY>).
Layer: transport (request check shared by app.api and the feature routers, e.g. app.jobs.md_summary_route).

Main: check_auth(authorization) — 401 if a key is configured and does not match; without a key everyone passes.
Depends on: app.config (API_KEY is read on every call — test patches apply).
Used by: app.api and the feature routers (*_route.py); a separate module so routers do not import app.api
(import cycle: app.api includes the routers).
"""

from fastapi import HTTPException

from app import config


def check_auth(authorization):
    if config.API_KEY and authorization != f"Bearer {config.API_KEY}":
        raise HTTPException(401, "Invalid API key")
