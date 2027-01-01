"""Lightweight OpenAI-compatible LLM router and proxy.

Run with:
    uvicorn router:app --host 0.0.0.0 --port 4000 --workers 1
"""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import os
import secrets
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from math import ceil, isfinite
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

# Load the .env file next to this module without overriding real environment variables.
load_dotenv(Path(__file__).resolve().with_name(".env"))

logger = logging.getLogger("llm_router")

APP_STARTED_AT = int(time.time())
MAX_REQUEST_BYTES = 32 * 1024 * 1024
MAX_ERROR_MESSAGE_CHARS = 500
MAX_RETRY_AFTER_SECONDS = 900.0
DEFAULT_COOLDOWN_SECONDS = 60.0


def _env_float(name: str, default: float) -> float:
    """Read a non-negative finite float from the environment."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError:
        logger.warning("Invalid %s value; using %.0f seconds.", name, default)
        return default
    if not isfinite(value) or value < 0:
        logger.warning("%s must be a non-negative number; using %.0f seconds.", name, default)
        return default
    return value


ROUTER_API_KEY = os.getenv("ROUTER_API_KEY", "").strip()
KEY_COOLDOWN_SECONDS = _env_float("KEY_COOLDOWN_SECONDS", DEFAULT_COOLDOWN_SECONDS)


@dataclass(frozen=True)
class ProviderSpec:
    """Static configuration for one upstream provider."""

    name: str
    env_var: str
    base_url: str
    default_model: str
    base_url_env: str | None = None


# Provider priority is the order of this tuple.
PROVIDER_SPECS: tuple[ProviderSpec, ...] = (
    ProviderSpec(
        "groq",
        "GROQ_API_KEYS",
        "https://api.groq.com/openai/v1/chat/completions",
        "llama-3.3-70b-versatile",
    ),
    ProviderSpec(
        "cerebras",
        "CEREBRAS_API_KEYS",
        "https://api.cerebras.ai/v1/chat/completions",
        "llama-3.3-70b",
    ),
    ProviderSpec(
        "gemini",
        "GEMINI_API_KEYS",
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "gemini-2.5-flash",
    ),
    ProviderSpec(
        "sambanova",
        "SAMBANOVA_API_KEYS",
        "https://api.sambanova.ai/v1/chat/completions",
        "Meta-Llama-3.3-70B-Instruct",
    ),
    ProviderSpec(
        "openrouter",
        "OPENROUTER_API_KEYS",
        "https://openrouter.ai/api/v1/chat/completions",
        "meta-llama/llama-3.3-70b-instruct:free",
    ),
    ProviderSpec(
        "github",
        "GITHUB_API_KEYS",
        "https://models.inference.ai.azure.com/chat/completions",
        "gpt-4o-mini",
    ),
    ProviderSpec(
        "mistral",
        "MISTRAL_API_KEYS",
        "https://api.mistral.ai/v1/chat/completions",
        "mistral-small-latest",
    ),
    ProviderSpec(
        "nvidia",
        "NVIDIA_API_KEYS",
        "https://integrate.api.nvidia.com/v1/chat/completions",
        "meta/llama-3.3-70b-instruct",
    ),
    ProviderSpec(
        "tokenharbor",
        "TOKENHARBOR_API_KEYS",
        "https://tokenharbor.ai/v1",
        "deepseek-v4.1-flash:free",
        "TOKENHARBOR_BASE_URL",
    ),
    ProviderSpec(
        "clod",
        "CLOD_API_KEYS",
        "https://api.clod.io/v1",
        "clod/gemma-4-31b-it",
        "CLOD_BASE_URL",
    ),
    ProviderSpec(
        "pollinations",
        "POLLINATIONS_API_KEYS",
        "https://gen.pollinations.ai/v1",
        "openai",
        "POLLINATIONS_BASE_URL",
    ),
)


def _parse_keys(raw: str) -> tuple[str, ...]:
    """Parse comma-separated keys, removing blanks and duplicates."""
    keys: list[str] = []
    seen: set[str] = set()
    for part in raw.split(","):
        key = part.strip()
        if key and key not in seen:
            seen.add(key)
            keys.append(key)
    return tuple(keys)


def _resolve_chat_url(base_url: str) -> str:
    """Accept either an API base URL or a full chat completions endpoint."""
    url = base_url.strip().rstrip("/")
    if not url.endswith("/chat/completions"):
        url = f"{url}/chat/completions"
    parsed = urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid provider base URL: {base_url!r}")
    return url


@dataclass
class ProviderState:
    """Mutable per-provider state: key rotation and cooldown tracking."""

    name: str
    env_var: str
    chat_url: str
    default_model: str
    keys: tuple[str, ...]
    _cycle: Iterator[int] = field(init=False, repr=False)
    cooldown_until: dict[int, float] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        # One independent round-robin cycle per provider.
        self._cycle = itertools.cycle(range(len(self.keys)))

    def next_start_index(self) -> int:
        return next(self._cycle)

    def prune_cooldowns(self, now: float) -> None:
        expired = [index for index, until in self.cooldown_until.items() if until <= now]
        for index in expired:
            del self.cooldown_until[index]

    def is_cooling(self, index: int, now: float) -> bool:
        return self.cooldown_until.get(index, 0.0) > now

    def cooldown_remaining(self, index: int, now: float) -> float:
        return max(0.0, self.cooldown_until.get(index, 0.0) - now)

    def start_cooldown(self, index: int, seconds: float, now: float) -> None:
        if seconds <= 0:
            return
        until = now + seconds
        if until > self.cooldown_until.get(index, 0.0):
            self.cooldown_until[index] = until


def _load_providers() -> tuple[ProviderState, ...]:
    """Build the active provider list, skipping providers without keys."""
    providers: list[ProviderState] = []
    for spec in PROVIDER_SPECS:
        keys = _parse_keys(os.getenv(spec.env_var, ""))
        if not keys:
            continue
        base_url = spec.base_url
        if spec.base_url_env:
            base_url = os.getenv(spec.base_url_env, "").strip() or spec.base_url
        providers.append(
            ProviderState(
                name=spec.name,
                env_var=spec.env_var,
                chat_url=_resolve_chat_url(base_url),
                default_model=spec.default_model,
                keys=keys,
            )
        )
    return tuple(providers)


ACTIVE_PROVIDERS: tuple[ProviderState, ...] = _load_providers()
PROVIDERS_BY_NAME: dict[str, ProviderState] = {provider.name: provider for provider in ACTIVE_PROVIDERS}
_http_client: httpx.AsyncClient | None = None


@dataclass
class AttemptFailure:
    """A single provider failure summary used for final error selection."""

    provider: str
    status: int | None
    message: str
    timed_out: bool = False
    cooling_down: bool = False
    retry_after: float | None = None


def _openai_error(
    status_code: int,
    message: str,
    error_type: str,
    code: str,
    *,
    headers: dict[str, str] | None = None,
    provider: str | None = None,
    param: str | None = None,
) -> JSONResponse:
    """Build an OpenAI-shaped error response."""
    response_headers = dict(headers or {})
    if provider:
        response_headers["X-Router-Provider"] = provider
    content = {
        "error": {
            "message": message,
            "type": error_type,
            "param": param,
            "code": code,
        }
    }
    return JSONResponse(status_code=status_code, content=content, headers=response_headers)


def _extract_error_message(body: bytes, fallback: str) -> str:
    """Pull a short human-readable message from an upstream error body."""
    text = ""
    try:
        payload = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        payload = None

    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict):
            value = error.get("message") or error.get("detail")
            if isinstance(value, str):
                text = value
        elif isinstance(error, str):
            text = error
        if not text:
            for key in ("message", "detail"):
                value = payload.get(key)
                if isinstance(value, str) and value.strip():
                    text = value
                    break

    if not text:
        text = body.decode("utf-8", errors="replace").strip()
    if not text:
        text = fallback

    text = " ".join(text.split())
    if len(text) > MAX_ERROR_MESSAGE_CHARS:
        text = f"{text[:MAX_ERROR_MESSAGE_CHARS].rstrip()}..."
    return text


def _retry_after_seconds(headers: httpx.Headers) -> float | None:
    """Parse Retry-After as seconds or an HTTP date, capped for safety."""
    raw = headers.get("retry-after")
    if not raw or not raw.strip():
        return None
    raw = raw.strip()
    try:
        seconds = float(raw)
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(raw)
        except (TypeError, ValueError, OverflowError):
            return None
        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=timezone.utc)
        seconds = (retry_at - datetime.now(timezone.utc)).total_seconds()
    if not isfinite(seconds) or seconds <= 0:
        return None
    return min(seconds, MAX_RETRY_AFTER_SECONDS)


async def _send_to_provider(
    client: httpx.AsyncClient,
    provider: ProviderState,
    model: str,
    payload: dict[str, Any],
    stream: bool,
) -> tuple[httpx.Response | None, AttemptFailure | None]:
    """Try each eligible key for one provider once, returning a live response on success."""
    now = time.monotonic()
    provider.prune_cooldowns(now)
    key_count = len(provider.keys)
    start = provider.next_start_index()

    last_failure: AttemptFailure | None = None
    skipped_for_cooldown = 0
    earliest_retry_after: float | None = None

    for offset in range(key_count):
        index = (start + offset) % key_count
        if provider.is_cooling(index, now):
            skipped_for_cooldown += 1
            remaining = provider.cooldown_remaining(index, now)
            if earliest_retry_after is None or remaining < earliest_retry_after:
                earliest_retry_after = remaining
            continue

        key = provider.keys[index]
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if stream else "application/json",
        }
        # Copy the payload so every attempt gets a model matching its provider.
        upstream_payload = dict(payload)
        upstream_payload["model"] = model
        request = client.build_request("POST", provider.chat_url, json=upstream_payload, headers=headers)
        started = time.monotonic()

        try:
            response = await client.send(request, stream=stream)
        except httpx.TimeoutException as exc:
            last_failure = AttemptFailure(
                provider=provider.name,
                status=None,
                message=f"request timed out ({type(exc).__name__})",
                timed_out=True,
            )
            logger.warning(
                "%s key #%d timed out after %.2fs (%s)",
                provider.name,
                index + 1,
                time.monotonic() - started,
                type(exc).__name__,
            )
            continue
        except httpx.HTTPError as exc:
            last_failure = AttemptFailure(
                provider=provider.name,
                status=None,
                message=f"connection error ({type(exc).__name__})",
            )
            logger.warning(
                "%s key #%d connection error after %.2fs (%s)",
                provider.name,
                index + 1,
                time.monotonic() - started,
                type(exc).__name__,
            )
            continue

        elapsed = time.monotonic() - started
        if 200 <= response.status_code < 300:
            logger.info(
                "%s key #%d -> HTTP %d in %.2fs (stream=%s, model=%s)",
                provider.name,
                index + 1,
                response.status_code,
                elapsed,
                stream,
                model,
            )
            return response, None

        status = response.status_code
        read_error: str | None = None
        try:
            body = await response.aread()
        except httpx.HTTPError as exc:
            body = b""
            read_error = type(exc).__name__
        finally:
            await response.aclose()

        retry_after = _retry_after_seconds(response.headers)
        if status == 429 and KEY_COOLDOWN_SECONDS > 0:
            cooldown_for = retry_after if retry_after is not None else KEY_COOLDOWN_SECONDS
            provider.start_cooldown(index, cooldown_for, time.monotonic())
        else:
            cooldown_for = None

        upstream_message = _extract_error_message(body, f"provider returned HTTP {status}")
        if status in (401, 403):
            client_message = "provider rejected the API key"
        elif 400 <= status < 500 and status != 429:
            client_message = upstream_message
        else:
            client_message = f"provider returned HTTP {status}"
        if read_error:
            client_message = f"provider returned HTTP {status}"

        logger.warning(
            "%s key #%d -> HTTP %d in %.2fs: %s",
            provider.name,
            index + 1,
            status,
            elapsed,
            "API key rejected" if status in (401, 403) else upstream_message,
        )
        last_failure = AttemptFailure(
            provider=provider.name,
            status=status,
            message=client_message,
            retry_after=cooldown_for,
        )

        # Auth, rate-limit, and server errors rotate to the next key.
        # Other 4xx responses skip the rest of this provider's keys but still
        # allow the outer loop to fall back to another provider.
        if status not in (401, 403, 429) and not 500 <= status < 600:
            return None, last_failure

    if last_failure is None and skipped_for_cooldown == key_count:
        if earliest_retry_after is None:
            earliest_retry_after = KEY_COOLDOWN_SECONDS or 1.0
        return None, AttemptFailure(
            provider=provider.name,
            status=429,
            message="all keys are cooling down",
            cooling_down=True,
            retry_after=earliest_retry_after,
        )
    return None, last_failure


async def _stream_upstream(
    upstream: httpx.Response,
    provider_name: str,
    model: str,
) -> AsyncIterator[bytes]:
    """Relay SSE bytes immediately and always close the upstream response."""
    try:
        async for chunk in upstream.aiter_bytes():
            if chunk:
                yield chunk
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        # Headers are already sent, so report the interruption inside the SSE stream.
        logger.warning("Stream from %s interrupted (%s, model=%s)", provider_name, type(exc).__name__, model)
        error_event = {
            "error": {
                "message": "Upstream stream interrupted before completion.",
                "type": "server_error",
                "param": None,
                "code": "upstream_stream_error",
            }
        }
        try:
            yield f"data: {json.dumps(error_event, separators=(',', ':'))}\n\n".encode("utf-8")
            yield b"data: [DONE]\n\n"
        except Exception:
            pass
    finally:
        try:
            await upstream.aclose()
        except Exception:
            logger.debug("Failed to close upstream stream cleanly", exc_info=True)


def _resolve_candidates(model: object) -> list[tuple[ProviderState, str]]:
    """Return providers and target models in the order they should be tried."""
    if not ACTIVE_PROVIDERS:
        return []

    raw_model = model.strip() if isinstance(model, str) else "auto"
    target_provider: ProviderState | None = None
    requested_model: str | None = None

    if raw_model and raw_model.lower() != "auto":
        prefix, separator, remainder = raw_model.partition("/")
        remainder = remainder.strip()
        if separator and remainder:
            candidate = PROVIDERS_BY_NAME.get(prefix.lower())
            if candidate is not None:
                target_provider = candidate
                requested_model = remainder

    candidates: list[tuple[ProviderState, str]] = []
    if target_provider is not None and requested_model is not None:
        candidates.append((target_provider, requested_model))
    for provider in ACTIVE_PROVIDERS:
        if provider is not target_provider:
            candidates.append((provider, provider.default_model))
    return candidates


def _all_providers_failed_response(
    real_failures: list[AttemptFailure],
    cooldown_failures: list[AttemptFailure],
    last_provider: str,
) -> JSONResponse:
    """Choose a client-facing status and message after every candidate fails."""
    if not real_failures:
        remaining = [
            failure.retry_after
            for failure in cooldown_failures
            if failure.retry_after is not None
        ]
        retry_after = min(remaining) if remaining else (KEY_COOLDOWN_SECONDS or 1.0)
        return _openai_error(
            429,
            "All configured provider keys are rate-limited. Please retry shortly.",
            "rate_limit_error",
            "all_keys_cooling_down",
            headers={"Retry-After": str(max(1, ceil(retry_after)))},
            provider=last_provider,
        )

    failure = real_failures[-1]
    provider = failure.provider or last_provider
    status = failure.status

    if status == 429:
        headers: dict[str, str] = {}
        if failure.retry_after is not None:
            headers["Retry-After"] = str(max(1, ceil(failure.retry_after)))
        return _openai_error(
            429,
            "All providers are rate-limited or unavailable for this request. Please retry shortly.",
            "rate_limit_error",
            "rate_limit_exceeded",
            headers=headers,
            provider=provider,
        )

    if status is not None and 400 <= status < 500:
        return _openai_error(
            status,
            f"Upstream provider '{failure.provider}' rejected the request (HTTP {status}): {failure.message}",
            "invalid_request_error",
            "upstream_request_rejected",
            provider=provider,
        )

    if failure.timed_out:
        return _openai_error(
            504,
            f"All providers failed for this request. Provider '{failure.provider}' timed out.",
            "server_error",
            "upstream_timeout",
            provider=provider,
        )

    return _openai_error(
        502,
        f"All providers failed for this request. Last error from '{failure.provider}': {failure.message}",
        "server_error",
        "upstream_unavailable",
        provider=provider,
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Create one shared HTTP client for the process and close it on shutdown."""
    global _http_client

    if not ROUTER_API_KEY:
        raise RuntimeError("ROUTER_API_KEY is required. Set it in .env (see .env.example).")
    if not ACTIVE_PROVIDERS:
        logger.warning("No provider API keys configured; chat completions will return HTTP 503.")

    timeout = httpx.Timeout(connect=10.0, read=120.0, write=10.0, pool=10.0)
    limits = httpx.Limits(max_connections=100, max_keepalive_connections=20, keepalive_expiry=30.0)
    _http_client = httpx.AsyncClient(
        timeout=timeout,
        limits=limits,
        follow_redirects=False,
        headers={"User-Agent": "llm-router/1.0"},
    )
    try:
        yield
    finally:
        client, _http_client = _http_client, None
        if client is not None:
            await client.aclose()


app = FastAPI(
    title="LLM Router",
    description="Lightweight OpenAI-compatible router with key rotation and provider fallback.",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS is enabled for browser-based and remote coding tools.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Router-Provider"],
)


def require_api_key(request: Request) -> None:
    """Validate the router bearer token in constant time."""
    if not ROUTER_API_KEY:
        raise HTTPException(status_code=503, detail="ROUTER_API_KEY is not configured on the server.")

    authorization = request.headers.get("authorization", "")
    scheme, _, credentials = authorization.partition(" ")
    credentials = credentials.strip()
    valid = (
        scheme.lower() == "bearer"
        and bool(credentials)
        and secrets.compare_digest(credentials.encode("utf-8"), ROUTER_API_KEY.encode("utf-8"))
    )
    if not valid:
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key.",
            headers={"WWW-Authenticate": "Bearer"},
        )


@app.exception_handler(StarletteHTTPException)
async def _handle_http_exception(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    """Render framework HTTP errors in the OpenAI error shape."""
    if exc.status_code == 401:
        error_type, code = "authentication_error", "invalid_api_key"
    elif exc.status_code >= 500:
        error_type, code = "server_error", f"http_{exc.status_code}"
    else:
        error_type, code = "invalid_request_error", f"http_{exc.status_code}"
    message = exc.detail if isinstance(exc.detail, str) else "Request failed."
    return _openai_error(
        exc.status_code,
        message,
        error_type,
        code,
        headers=dict(exc.headers) if exc.headers else None,
    )


@app.exception_handler(Exception)
async def _handle_unexpected_exception(request: Request, exc: Exception) -> JSONResponse:
    """Return a generic JSON error without exposing internals."""
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return _openai_error(500, "Internal server error.", "server_error", "internal_error")


@app.get("/health")
async def health() -> dict[str, Any]:
    """Public liveness endpoint with non-sensitive provider state."""
    now = time.monotonic()
    cooldown_count = 0
    for provider in ACTIVE_PROVIDERS:
        provider.prune_cooldowns(now)
        cooldown_count += len(provider.cooldown_until)

    return {
        "status": "ok" if ACTIVE_PROVIDERS else "degraded",
        "active_providers": [provider.name for provider in ACTIVE_PROVIDERS],
        "key_counts": {provider.name: len(provider.keys) for provider in ACTIVE_PROVIDERS},
        "cooldown_count": cooldown_count,
    }


@app.get("/v1/models", dependencies=[Depends(require_api_key)])
async def list_models() -> dict[str, Any]:
    """Return the auto route plus the default model of every active provider."""
    models: list[dict[str, Any]] = [
        {
            "id": "auto",
            "object": "model",
            "created": APP_STARTED_AT,
            "owned_by": "router",
        }
    ]
    for provider in ACTIVE_PROVIDERS:
        models.append(
            {
                "id": f"{provider.name}/{provider.default_model}",
                "object": "model",
                "created": APP_STARTED_AT,
                "owned_by": provider.name,
            }
        )
    return {"object": "list", "data": models}


@app.post("/v1/chat/completions", dependencies=[Depends(require_api_key)])
async def chat_completions(request: Request) -> Response:
    """Proxy chat completions with key rotation, cooldowns, and provider fallback."""
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > MAX_REQUEST_BYTES:
                return _openai_error(
                    413,
                    "Request body is too large.",
                    "invalid_request_error",
                    "request_too_large",
                )
        except ValueError:
            pass

    raw_body = await request.body()
    if len(raw_body) > MAX_REQUEST_BYTES:
        return _openai_error(
            413,
            "Request body is too large.",
            "invalid_request_error",
            "request_too_large",
        )

    try:
        payload = json.loads(raw_body)
    except (ValueError, UnicodeDecodeError):
        return _openai_error(
            400,
            "Request body must be valid JSON.",
            "invalid_request_error",
            "invalid_json",
        )
    if not isinstance(payload, dict):
        return _openai_error(
            400,
            "Request body must be a JSON object.",
            "invalid_request_error",
            "invalid_request",
        )

    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        return _openai_error(
            400,
            "'messages' must be a non-empty array.",
            "invalid_request_error",
            "invalid_messages",
            param="messages",
        )

    stream_value = payload.get("stream", False)
    if not isinstance(stream_value, bool):
        return _openai_error(
            400,
            "'stream' must be a boolean.",
            "invalid_request_error",
            "invalid_stream",
            param="stream",
        )
    stream = stream_value

    model_value = payload.get("model", "auto")
    if model_value is None:
        model = "auto"
    elif isinstance(model_value, str):
        model = model_value.strip() or "auto"
    else:
        return _openai_error(
            400,
            "'model' must be a string.",
            "invalid_request_error",
            "invalid_model",
            param="model",
        )

    candidates = _resolve_candidates(model)
    if not candidates:
        return _openai_error(
            503,
            "No providers are configured. Add at least one provider API key to .env and restart the router.",
            "server_error",
            "no_providers_configured",
        )

    client = _http_client
    if client is None:
        return _openai_error(
            503,
            "Router HTTP client is not initialized.",
            "server_error",
            "router_unavailable",
        )

    real_failures: list[AttemptFailure] = []
    cooldown_failures: list[AttemptFailure] = []

    for provider, target_model in candidates:
        upstream_response, failure = await _send_to_provider(
            client, provider, target_model, payload, stream
        )
        if upstream_response is not None:
            if stream:
                return StreamingResponse(
                    _stream_upstream(upstream_response, provider.name, target_model),
                    media_type="text/event-stream",
                    headers={
                        "X-Router-Provider": provider.name,
                        "Cache-Control": "no-cache, no-transform",
                        "X-Accel-Buffering": "no",
                    },
                )
            # The upstream body is already read and decompressed by httpx.
            content_type = upstream_response.headers.get("content-type", "application/json")
            return Response(
                content=upstream_response.content,
                status_code=upstream_response.status_code,
                media_type=content_type,
                headers={"X-Router-Provider": provider.name},
            )

        if failure is not None:
            if failure.cooling_down:
                cooldown_failures.append(failure)
            else:
                real_failures.append(failure)

    return _all_providers_failed_response(
        real_failures,
        cooldown_failures,
        candidates[-1][0].name,
    )
