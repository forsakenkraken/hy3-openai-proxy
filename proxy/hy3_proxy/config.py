"""Runtime configuration for the Hy3 OpenAI-compatible proxy.

All settings come from environment variables (or a local .env file when
python-dotenv is installed). The module exposes a single ``Settings``
instance at import time — every other module just does
``from .config import settings`` and reads attributes off it.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Optional

try:
    # python-dotenv is optional but convenient for local dev.
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


def _getenv(name: str, default: str = "") -> str:
    """Read an env var, stripped of surrounding whitespace."""
    return os.environ.get(name, default).strip()


def _getenv_int(name: str, default: int) -> int:
    raw = _getenv(name, "")
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _getenv_float(name: str, default: Optional[float]) -> Optional[float]:
    raw = _getenv(name, "")
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    # Upstream Hy3 Gradio Space
    hy3_space_url: str
    hy3_api_name: str
    hy3_model_name: str

    # Default sampling knobs (None = let upstream decide)
    hy3_default_reasoning_effort: str
    hy3_default_temperature: Optional[float]
    hy3_default_max_tokens: Optional[int]
    hy3_default_top_p: Optional[float]

    # Proxy server
    host: str
    port: int
    proxy_api_key: str  # empty string disables auth
    hy3_request_timeout: int
    log_level: str

    # Derived
    auth_enabled: bool = field(init=False)
    hy3_api_name_resolved: str = field(init=False)

    def __post_init__(self) -> None:
        # Frozen dataclass → use object.__setattr__ to write derived fields.
        object.__setattr__(self, "auth_enabled", bool(self.proxy_api_key))
        # gradio_client expects api_name WITHOUT the leading slash when
        # passed as a positional arg, but WITH it when passed as a kwarg
        # via Client.predict(api_name=...). Normalize to the leading-slash
        # form here so the rest of the code doesn't have to think about it.
        name = self.hy3_api_name.strip()
        if not name.startswith("/"):
            name = "/" + name
        object.__setattr__(self, "hy3_api_name_resolved", name)


def _load_settings() -> Settings:
    return Settings(
        hy3_space_url=_getenv("HY3_SPACE_URL", "https://tencent-hy3.hf.space"),
        hy3_api_name=_getenv("HY3_API_NAME", "/chat"),
        hy3_model_name=_getenv("HY3_MODEL_NAME", "hy3"),
        hy3_default_reasoning_effort=_getenv(
            "HY3_DEFAULT_REASONING_EFFORT", "high"
        ).lower() or "high",
        hy3_default_temperature=_getenv_float("HY3_DEFAULT_TEMPERATURE", None),
        hy3_default_max_tokens=(
            _getenv_int("HY3_DEFAULT_MAX_TOKENS", 0) or None
        ),
        hy3_default_top_p=_getenv_float("HY3_DEFAULT_TOP_P", None),
        host=_getenv("HOST", "0.0.0.0"),
        port=_getenv_int("PORT", 8787),
        proxy_api_key=_getenv("PROXY_API_KEY", ""),
        hy3_request_timeout=_getenv_int("HY3_REQUEST_TIMEOUT", 300),
        log_level=_getenv("LOG_LEVEL", "INFO").upper(),
    )


settings = _load_settings()


def configure_logging() -> None:
    """Module-level logging setup. Idempotent — safe to call multiple times."""
    level = getattr(logging, settings.log_level, logging.INFO)
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=level,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
    else:
        logging.getLogger().setLevel(level)


configure_logging()
logger = logging.getLogger("hy3_proxy")
