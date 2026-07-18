"""Pydantic models for the OpenAI Chat Completions API.

Strictly follows the OpenAI Chat Completions specification (2026),
with the widely-adopted DeepSeek-style ``reasoning_content`` extension
for chain-of-thought streaming (now standard across vLLM / GLM /
Qwen3 / Hy3 reasoning models).

These models are intentionally permissive: unknown fields are kept
(``model_config = ConfigDict(extra="allow")``) so that new OpenAI
parameters pass through without breaking the proxy. We only formally
model the fields we actually act on.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field


# ─── Request models ─────────────────────────────────────────────────────


class FunctionDefinition(BaseModel):
    """OpenAI tool's ``function`` sub-object."""

    model_config = ConfigDict(extra="allow")

    name: str
    description: Optional[str] = None
    parameters: Dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )
    # OpenAI "strict mode" — pass through if present.
    strict: Optional[bool] = None


class Tool(BaseModel):
    """A single entry in the ``tools`` array."""

    model_config = ConfigDict(extra="allow")

    type: Literal["function"] = "function"
    function: FunctionDefinition


class ToolChoiceFunction(BaseModel):
    """``tool_choice`` value that pins a specific function."""

    type: Literal["function"] = "function"
    function: Dict[str, str]  # {"name": "..."}


class ChatCompletionMessageToolCall(BaseModel):
    """A tool call attached to an assistant message."""

    model_config = ConfigDict(extra="allow")

    id: str
    type: Literal["function"] = "function"
    function: "FunctionCall"


class FunctionCall(BaseModel):
    """``function`` sub-object inside a tool call."""

    model_config = ConfigDict(extra="allow")

    name: str
    # IMPORTANT: per OpenAI spec this is a JSON-encoded STRING, not a dict.
    # Many agents do json.loads(arguments) directly. Keep as str.
    arguments: str = ""


# Fix forward ref.
ChatCompletionMessageToolCall.model_rebuild()


class Message(BaseModel):
    """A single message in the ``messages`` array.

    Fields are intentionally permissive — different roles use different
    subsets (e.g. only assistant messages have ``tool_calls``, only
    tool messages have ``tool_call_id``).
    """

    model_config = ConfigDict(extra="allow")

    role: Literal["system", "user", "assistant", "tool"]
    content: Optional[Union[str, List[Dict[str, Any]]]] = None
    # Assistant-only: prior tool calls recorded in history.
    tool_calls: Optional[List[ChatCompletionMessageToolCall]] = None
    # Assistant-only: chain-of-thought (DeepSeek/Hy3 extension).
    reasoning_content: Optional[str] = None
    # Tool-result-only: which tool_call_id this result answers.
    tool_call_id: Optional[str] = None
    # Optional display name (OpenAI added this in 2024).
    name: Optional[str] = None


class ResponseFormat(BaseModel):
    """``response_format`` parameter."""

    model_config = ConfigDict(extra="allow")

    type: Literal["text", "json_object", "json_schema"] = "text"
    json_schema: Optional[Dict[str, Any]] = None


class ChatCompletionRequest(BaseModel):
    """``POST /v1/chat/completions`` request body."""

    model_config = ConfigDict(extra="allow")

    model: str
    messages: List[Message]
    stream: bool = False

    # Sampling knobs (all optional — omitted = upstream default).
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    max_tokens: Optional[int] = None
    max_completion_tokens: Optional[int] = None  # OpenAI's newer name
    n: Optional[int] = 1
    stop: Optional[Union[str, List[str]]] = None
    presence_penalty: Optional[float] = None
    frequency_penalty: Optional[float] = None
    logit_bias: Optional[Dict[str, float]] = None
    seed: Optional[int] = None
    user: Optional[str] = None

    # Reasoning model extension (OpenAI o-series + adopted widely).
    reasoning_effort: Optional[str] = None  # "low" | "medium" | "high" | "no_think"

    # Tool calling.
    tools: Optional[List[Tool]] = None
    tool_choice: Optional[Union[str, ToolChoiceFunction]] = None
    parallel_tool_calls: Optional[bool] = None

    # Structured outputs.
    response_format: Optional[ResponseFormat] = None

    # Misc passthroughs we accept but don't act on.
    stream_options: Optional[Dict[str, Any]] = None


# ─── Response models (non-streaming) ────────────────────────────────────


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChoiceMessage(BaseModel):
    """The ``message`` field inside a non-streaming choice."""

    model_config = ConfigDict(extra="allow")

    role: Literal["assistant"] = "assistant"
    content: Optional[str] = None
    reasoning_content: Optional[str] = None
    tool_calls: Optional[List[ChatCompletionMessageToolCall]] = None


class Choice(BaseModel):
    """A single choice in a non-streaming response."""

    model_config = ConfigDict(extra="allow")

    index: int = 0
    message: ChoiceMessage
    finish_reason: Optional[str] = "stop"
    logprobs: Optional[Any] = None


class ChatCompletionResponse(BaseModel):
    """``POST /v1/chat/completions`` non-streaming response."""

    model_config = ConfigDict(extra="allow")

    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: List[Choice]
    usage: Usage = Field(default_factory=Usage)
    system_fingerprint: Optional[str] = None


# ─── Response models (streaming) ────────────────────────────────────────


class Delta(BaseModel):
    """The ``delta`` field inside a streamed chunk.

    All fields optional — the first chunk carries ``role``, middle
    chunks carry ``content`` / ``reasoning_content`` / ``tool_calls``,
    the final chunk carries an empty delta + ``finish_reason``.
    """

    model_config = ConfigDict(extra="allow")

    role: Optional[Literal["assistant"]] = None
    content: Optional[str] = None
    reasoning_content: Optional[str] = None
    tool_calls: Optional[List["DeltaToolCall"]] = None


class DeltaToolCall(BaseModel):
    """A streamed tool-call delta.

    ``index`` is REQUIRED for streamed tool calls (per OpenAI spec)
    so the client can accumulate by position. ``id`` and ``function.name``
    only appear on the FIRST delta for a given index; subsequent deltas
    only carry ``function.arguments`` fragments.
    """

    model_config = ConfigDict(extra="allow")

    index: int = 0
    id: Optional[str] = None
    type: Optional[Literal["function"]] = None
    function: Optional["DeltaFunction"] = None


class DeltaFunction(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: Optional[str] = None
    arguments: Optional[str] = None


Delta.model_rebuild()
DeltaToolCall.model_rebuild()


class ChunkChoice(BaseModel):
    """A single choice inside a streamed chunk."""

    model_config = ConfigDict(extra="allow")

    index: int = 0
    delta: Delta = Field(default_factory=Delta)
    finish_reason: Optional[str] = None
    logprobs: Optional[Any] = None


class ChatCompletionChunk(BaseModel):
    """A single ``data: {...}`` SSE payload."""

    model_config = ConfigDict(extra="allow")

    id: str
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int
    model: str
    choices: List[ChunkChoice]
    system_fingerprint: Optional[str] = None


# ─── /v1/models response ────────────────────────────────────────────────


class ModelInfo(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int
    owned_by: str = "tencent"


class ModelList(BaseModel):
    object: Literal["list"] = "list"
    data: List[ModelInfo]


# ─── Error response ─────────────────────────────────────────────────────


class ErrorResponse(BaseModel):
    """OpenAI-style error envelope."""

    error: Dict[str, Any]


__all__ = [
    "FunctionDefinition",
    "Tool",
    "ToolChoiceFunction",
    "FunctionCall",
    "ChatCompletionMessageToolCall",
    "Message",
    "ResponseFormat",
    "ChatCompletionRequest",
    "Usage",
    "ChoiceMessage",
    "Choice",
    "ChatCompletionResponse",
    "Delta",
    "DeltaToolCall",
    "DeltaFunction",
    "ChunkChoice",
    "ChatCompletionChunk",
    "ModelInfo",
    "ModelList",
    "ErrorResponse",
]
