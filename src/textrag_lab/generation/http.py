"""Small secure JSON-over-HTTP helpers for generator providers."""

from __future__ import annotations

import json
import socket
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from textrag_lab.generation.base import GeneratorError


def post_json(
    *,
    provider: str,
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout_seconds: int,
    model: str,
    sensitive_values: tuple[str, ...] = (),
) -> dict[str, Any]:
    """POST JSON and return a mapping with sanitized provider errors."""
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            body = response.read().decode("utf-8")
    except HTTPError as exc:
        detail = _safe_provider_detail(exc, sensitive_values)
        if exc.code in {401, 403}:
            message = f"{provider} authentication failed. Check the API key."
        elif exc.code == 404:
            message = f"{provider} model or endpoint is unavailable for model '{model}'."
        elif exc.code == 429:
            message = f"{provider} rate limit or quota was exceeded."
        else:
            message = f"{provider} returned HTTP {exc.code}."
        if detail:
            message = f"{message} Details: {detail}"
        raise GeneratorError(message) from exc
    except (TimeoutError, socket.timeout) as exc:
        raise GeneratorError(f"{provider} request timed out after {timeout_seconds} seconds.") from exc
    except URLError as exc:
        raise GeneratorError(f"Could not connect to {provider}. Check the endpoint and network connection.") from exc
    except OSError as exc:
        raise GeneratorError(f"{provider} network request failed.") from exc

    try:
        result = json.loads(body)
    except json.JSONDecodeError as exc:
        raise GeneratorError(f"{provider} returned invalid JSON.") from exc
    if not isinstance(result, dict):
        raise GeneratorError(f"{provider} returned an invalid response object.")
    return result


def _safe_provider_detail(exc: HTTPError, sensitive_values: tuple[str, ...]) -> str:
    try:
        body = exc.read().decode("utf-8", errors="replace")
    except Exception:  # noqa: BLE001 - error reporting must never mask the HTTP failure.
        return ""
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        return ""
    error = payload.get("error") if isinstance(payload, dict) else None
    if isinstance(error, dict):
        detail = error.get("message") or error.get("type")
    else:
        detail = error
    if not isinstance(detail, str):
        return ""
    for secret in sensitive_values:
        if secret:
            detail = detail.replace(secret, "[REDACTED]")
    detail = " ".join(detail.split())
    return detail[:300]
