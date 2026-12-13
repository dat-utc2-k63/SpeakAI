"""Centralized secret and environment configuration loader for SpeakAI-Eval Local & Docker.

All Python scripts and backend AI endpoints read configuration from:
  1. `<repo>/.env` (loaded into process environment without overriding real env vars)
  2. Process environment variables (`os.environ`)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Tuple
from urllib.parse import quote_plus

ROOT = Path(__file__).resolve().parent
DEFAULT_ENV_FILE = ROOT / ".env"

DEFAULT_LLM_ENDPOINT = "https://api.deepseek.com/chat/completions"
DEFAULT_LLM_MODEL = "deepseek-flash"

DEFAULT_QDRANT_URL = "http://127.0.0.1:6333"
DEFAULT_QDRANT_COLLECTION = "speakai_asr_corrections"
DEFAULT_QDRANT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"

_ENV_LOADED = False


def _parse_env_file_fallback(path: Path, *, override: bool = False) -> None:
    """Minimal `.env` parser when `python-dotenv` is unavailable."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if override or key not in os.environ:
            os.environ[key] = value


def load_project_env(env_path: str | Path | None = None, *, override: bool = False) -> bool:
    """Load environment variables from `.env` if present. Safe to call repeatedly."""
    global _ENV_LOADED
    path = Path(env_path) if env_path is not None else DEFAULT_ENV_FILE
    if _ENV_LOADED and env_path is None and not override:
        return path.is_file()

    if path.is_file():
        try:
            from dotenv import load_dotenv

            load_dotenv(dotenv_path=path, override=override)
        except ImportError:
            _parse_env_file_fallback(path, override=override)

    if env_path is None:
        _ENV_LOADED = True
    return path.is_file()


def get_secret(name: str, default: str = "", *, aliases: Tuple[str, ...] = ()) -> str:
    """Resolve a secret from `.env` or environment variables."""
    load_project_env()
    candidates = (name, *aliases)

    for key in candidates:
        val = (os.getenv(key) or "").strip()
        if val:
            return val

    return default


def get_database_url() -> str:
    """Return PostgreSQL connection URI from `DATABASE_URL` or `POSTGRES_*` env vars."""
    direct = get_secret("DATABASE_URL")
    if direct:
        return direct
    user = get_secret("POSTGRES_USER", default="speakai")
    password = get_secret("POSTGRES_PASSWORD", default="speakai_pg_2026")
    host = get_secret("POSTGRES_HOST", default="127.0.0.1")
    port = get_secret("POSTGRES_PORT", default="5432")
    db = get_secret("POSTGRES_DB", default="speakai")
    return f"postgresql://{quote_plus(user)}:{quote_plus(password)}@{host}:{port}/{db}"


def get_jwt_secret() -> str:
    """Return shared HMAC-SHA256 JWT secret used to verify web auth tokens."""
    return get_secret("JWT_SECRET", default="speakai_jwt_secret_key_2026_local")


def get_llm_api_key() -> str:
    """Return optional server-side fallback LLM API key."""
    return get_secret(
        "LLM_API_KEY",
        aliases=("DEEPSEEK_API_KEY", "SPEAKAI_LLM_API_KEY"),
    )


def get_qdrant_url() -> str:
    """Return local Qdrant HTTP URL (VPS-only bare-metal instance)."""
    return get_secret("QDRANT_URL", default=DEFAULT_QDRANT_URL).rstrip("/") or DEFAULT_QDRANT_URL


def get_qdrant_collection() -> str:
    """Return Qdrant collection name for global verified ASR corrections."""
    return get_secret("QDRANT_COLLECTION", default=DEFAULT_QDRANT_COLLECTION) or DEFAULT_QDRANT_COLLECTION


def get_qdrant_embed_model() -> str:
    """Return CPU ONNX embedding model name for fastembed."""
    return get_secret("QDRANT_EMBED_MODEL", default=DEFAULT_QDRANT_EMBED_MODEL) or DEFAULT_QDRANT_EMBED_MODEL


def is_asr_rag_enabled() -> bool:
    """Return whether Qdrant RAG lookup is enabled for ASR post-editing."""
    raw = get_secret("ASR_RAG_ENABLED", default="true").strip().lower()
    return raw not in ("0", "false", "no", "off")
