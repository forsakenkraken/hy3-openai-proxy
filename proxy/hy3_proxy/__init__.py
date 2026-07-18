"""Hy3 OpenAI-Compatible API Proxy.

Exposes the tencent/Hy3 Hugging Face Space as a standard OpenAI
Chat Completions API server. Drop-in backend for OpenClaw / Hermes
Agent / Agent Zero / LangChain / the official openai SDK.
"""

from .config import settings

__all__ = ["settings"]
__version__ = "0.1.0"
