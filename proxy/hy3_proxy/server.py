"""FastAPI server exposing the Hy3 chat backend as an OpenAI-compatible API.

Endpoints
---------
* ``POST /v1/chat/completions``  — streaming + non-streaming
* ``GET  /v1/models``             — list available models
* ``GET  /v1/health``             — liveness probe
* ``GET  /``                      — minimal landing page

The streaming route uses ``StreamingResponse`` to emit OpenAI-style
``data: {...}\\n\\n`` SSE lines. The actual upstream call runs in a
background thread (driven by gradio_client's ``Job``), and we poll
``job.outputs`` to extract new yields as they arrive.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from .config import settings
from .models import (
    ChatCompletionRequest,
    ErrorResponse,
    ModelInfo,
    ModelList,
)
from .streamer import (
    build_non_streaming_response,
    stream_openai_chunks,
)
from .translator import translate_request

logger = logging.getLogger(__name__)


# ─── Upstream client (lazy-initialized singleton) ──────────────────────


_client_lock = threading.Lock()
_gradio_client: Any = None
_gradio_client_at: float = 0.0


def _get_gradio_client() -> Any:
    """Lazily build a singleton ``gradio_client.Client``.

    Re-used across requests to amortize the view-API fetch. Will be
    rebuilt if it's older than 1 hour (Space may have cycled in the
    meantime).
    """
    global _gradio_client, _gradio_client_at

    now = time.monotonic()
    if (
        _gradio_client is not None
        and now - _gradio_client_at < 3600  # 1 hour
    ):
        return _gradio_client

    with _client_lock:
        # Double-check after acquiring the lock.
        if (
            _gradio_client is not None
            and now - _gradio_client_at < 3600
        ):
            return _gradio_client

        from gradio_client import Client  # imported lazily

        logger.info("connecting to Hy3 Space: %s", settings.hy3_space_url)
        client = Client(src=settings.hy3_space_url, verbose=False)
        _gradio_client = client
        _gradio_client_at = now
        logger.info("Hy3 client ready (api_name=%s)", settings.hy3_api_name_resolved)
        return _gradio_client


# ─── Upstream yield iterator ────────────────────────────────────────────


def _iter_api_chat_yields(
    api_chat_kwargs: Dict[str, Any],
    request_timeout: float,
) -> Iterator[Tuple[str, str, List[Dict[str, Any]], List[Dict[str, Any]]]]:
    """Submit the api_chat call and yield each cumulative snapshot.

    Polls ``job.outputs`` in a tight loop. New yields (appended to the
    list by gradio_client's background thread) are passed through as
    soon as they appear. Returns when the job finishes.

    Raises any exception the upstream produced.
    """
    client = _get_gradio_client()
    api_name = settings.hy3_api_name_resolved

    logger.debug("submitting api_chat: %s", api_name)
    job = client.submit(api_name=api_name, **api_chat_kwargs)

    seen_count = 0
    last_poll = time.monotonic()
    start_time = last_poll

    while True:
        # Check job state.
        if job.done():
            # Drain any final yields.
            outputs = job.outputs()
            for i in range(seen_count, len(outputs)):
                yield _normalize_yield(outputs[i])
            seen_count = len(outputs)

            # Surface any exception.
            exc = job.exception()
            if exc is not None:
                raise exc
            return

        # Poll for new outputs.
        outputs = job.outputs()
        new_count = len(outputs)
        if new_count > seen_count:
            for i in range(seen_count, new_count):
                yield _normalize_yield(outputs[i])
            seen_count = new_count
            last_poll = time.monotonic()
        else:
            # No new yields — check timeout.
            now = time.monotonic()
            if now - start_time > request_timeout:
                logger.warning(
                    "upstream api_chat exceeded %.1fs total — cancelling",
                    request_timeout,
                )
                try:
                    job.cancel()
                except Exception:
                    pass
                raise TimeoutError(
                    f"upstream api_chat exceeded {request_timeout:.1f}s timeout"
                )
            # Brief sleep to avoid burning CPU.
            time.sleep(0.02)


def _normalize_yield(
    raw: Any,
) -> Tuple[str, str, List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Coerce a single api_chat yield into a 4-tuple.

    Hy3's ``api_chat`` yields ``(content, reasoning_content, tool_calls,
    updated_history)``. gradio_client may unwrap the tuple or keep it
    depending on the number of outputs — handle both shapes.
    """
    if isinstance(raw, tuple) and len(raw) == 4:
        content, reasoning, tool_calls, history = raw
    elif isinstance(raw, (list, tuple)) and len(raw) == 4:
        content, reasoning, tool_calls, history = raw
    else:
        # Unexpected shape — best-effort coercion.
        logger.warning("unexpected api_chat yield shape: %r", type(raw))
        content = str(raw) if raw is not None else ""
        reasoning = ""
        tool_calls = []
        history = []

    return (
        str(content or ""),
        str(reasoning or ""),
        list(tool_calls or []),
        list(history or []),
    )


# ─── FastAPI app ────────────────────────────────────────────────────────


def create_app() -> FastAPI:
    app = FastAPI(
        title="Hy3 OpenAI-Compatible API",
        description=(
            "OpenAI-compatible proxy for the Tencent Hy3 chat model hosted on "
            "Hugging Face Spaces. Drop-in backend for OpenClaw / Hermes Agent / "
            "Agent Zero / LangChain / the official openai SDK."
        ),
        version="0.1.0",
    )

    # Permissive CORS — agents may run from browsers (rare) or servers.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ─── Optional bearer auth ──────────────────────────────────────────
    @app.middleware("http")
    async def bearer_auth(request: Request, call_next):
        if not settings.auth_enabled:
            return await call_next(request)
        # Only enforce on /v1/* routes.
        if not request.url.path.startswith("/v1/"):
            return await call_next(request)
        auth = request.headers.get("Authorization", "")
        if not auth.startswith("Bearer "):
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content=ErrorResponse(
                    error={"message": "missing bearer token", "type": "invalid_request_error"}
                ).model_dump(),
            )
        token = auth[len("Bearer "):].strip()
        if token != settings.proxy_api_key:
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content=ErrorResponse(
                    error={"message": "invalid bearer token", "type": "invalid_request_error"}
                ).model_dump(),
            )
        return await call_next(request)

    # ─── /v1/chat/completions ──────────────────────────────────────────
    @app.post("/v1/chat/completions")
    async def chat_completions(request: ChatCompletionRequest):
        try:
            api_chat_kwargs = translate_request(request)
        except ValueError as e:
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content=ErrorResponse(
                    error={"message": str(e), "type": "invalid_request_error"}
                ).model_dump(),
            )

        # Determine stream_options.include_usage
        include_usage = False
        if request.stream_options and isinstance(request.stream_options, dict):
            include_usage = bool(request.stream_options.get("include_usage", False))

        if request.stream:
            return _stream_response(api_chat_kwargs, request.model, include_usage)
        else:
            return _non_stream_response(api_chat_kwargs, request.model)

    def _stream_response(
        api_chat_kwargs: Dict[str, Any],
        model: str,
        include_usage: bool,
    ) -> StreamingResponse:
        """Stream SSE chunks to the client."""

        def event_stream() -> Iterator[str]:
            try:
                yields = _iter_api_chat_yields(
                    api_chat_kwargs,
                    request_timeout=float(settings.hy3_request_timeout),
                )
                for sse_line in stream_openai_chunks(
                    yields, model=model, include_usage=include_usage
                ):
                    yield sse_line
            except Exception as e:
                logger.exception("stream failed: %s", e)
                # Emit a final error chunk the OpenAI way.
                err_payload = {
                    "error": {
                        "message": str(e),
                        "type": "internal_error",
                    }
                }
                import json
                yield "data: " + json.dumps(err_payload) + "\n\n"
                yield "data: [DONE]\n\n"

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",  # disable proxy buffering (nginx)
            },
        )

    def _non_stream_response(
        api_chat_kwargs: Dict[str, Any],
        model: str,
    ) -> JSONResponse:
        """Buffer the full stream and return one JSON object."""
        try:
            yields = _iter_api_chat_yields(
                api_chat_kwargs,
                request_timeout=float(settings.hy3_request_timeout),
            )
            final_snapshot: Tuple[str, str, List[Dict[str, Any]], List[Dict[str, Any]]] = (
                "", "", [], []
            )
            for snap in yields:
                final_snapshot = snap
        except TimeoutError as e:
            return JSONResponse(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                content=ErrorResponse(
                    error={"message": str(e), "type": "timeout_error"}
                ).model_dump(),
            )
        except Exception as e:
            logger.exception("non-stream failed: %s", e)
            return JSONResponse(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                content=ErrorResponse(
                    error={"message": str(e), "type": "internal_error"}
                ).model_dump(),
            )

        response = build_non_streaming_response(final_snapshot, model=model)
        return JSONResponse(content=response)

    # ─── /v1/models ────────────────────────────────────────────────────
    @app.get("/v1/models")
    async def list_models():
        return ModelList(
            data=[
                ModelInfo(
                    id=settings.hy3_model_name,
                    created=int(time.time()),
                    owned_by="tencent",
                )
            ]
        )

    # ─── /v1/models/{model_id} ─────────────────────────────────────────
    @app.get("/v1/models/{model_id}")
    async def get_model(model_id: str):
        if model_id != settings.hy3_model_name:
            return JSONResponse(
                status_code=status.HTTP_404_NOT_FOUND,
                content=ErrorResponse(
                    error={
                        "message": f"model '{model_id}' not found",
                        "type": "invalid_request_error",
                    }
                ).model_dump(),
            )
        return ModelInfo(
            id=settings.hy3_model_name,
            created=int(time.time()),
            owned_by="tencent",
        )

    # ─── /v1/health and / ──────────────────────────────────────────────
    @app.get("/v1/health")
    async def health():
        return {"status": "ok", "upstream": settings.hy3_space_url}

    @app.get("/")
    async def root():
        return {
            "service": "hy3-openai-proxy",
            "version": "0.1.0",
            "endpoints": [
                "POST /v1/chat/completions",
                "GET  /v1/models",
                "GET  /v1/health",
            ],
            "model": settings.hy3_model_name,
            "upstream": settings.hy3_space_url,
        }

    return app


# Module-level app instance for ``uvicorn hy3_proxy.server:app``.
app = create_app()


def main() -> None:
    """Run the server with uvicorn when invoked as ``python -m hy3_proxy.server``."""
    import uvicorn

    uvicorn.run(
        "hy3_proxy.server:app",
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level.lower(),
        reload=False,
    )


if __name__ == "__main__":
    main()
