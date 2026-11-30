"""Shared httpx client with tenacity retries and atomic disk writes (TICKET-02)."""

import os
from collections.abc import Mapping
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

import httpx
from tenacity import (
    RetryCallState,
    Retrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)
from tenacity.wait import wait_base

RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 502, 503, 504})
DEFAULT_USER_AGENT = "eu-national-interests-nlp/0.1"
_MAX_RETRY_AFTER_SECONDS = 120.0
_STREAM_CHUNK_SIZE = 65536


class _RetryableHTTPStatusError(Exception):
    """Internal marker exception carrying retryable HTTP response and optional Retry-After."""

    def __init__(self, response: httpx.Response, retry_after: float | None = None) -> None:
        super().__init__(f"Retryable HTTP status {response.status_code}")
        self.response = response
        self.retry_after = retry_after


def _parse_retry_after(response: httpx.Response) -> float | None:
    """Parse HTTP Retry-After header (seconds or HTTP-date) into clamped seconds."""
    if response.status_code != 429:
        return None
    raw = response.headers.get("Retry-After")
    if not raw:
        return None
    value = raw.strip()
    try:
        seconds = float(value)
        return max(0.0, min(seconds, _MAX_RETRY_AFTER_SECONDS))
    except ValueError:
        pass
    try:
        target_dt = parsedate_to_datetime(value)
        if target_dt.tzinfo is None:
            target_dt = target_dt.replace(tzinfo=UTC)
        delta = (target_dt - datetime.now(UTC)).total_seconds()
        return max(0.0, min(delta, _MAX_RETRY_AFTER_SECONDS))
    except (TypeError, ValueError, OverflowError):
        return None


class _RetryAfterOrExponentialWait(wait_base):
    """Wait Retry-After duration on HTTP 429 when provided, else exponential jitter."""

    def __init__(self, initial: float = 1.0, max_wait: float = 30.0) -> None:
        self._fallback = wait_exponential_jitter(initial=initial, max=max_wait)

    def __call__(self, retry_state: RetryCallState) -> float:
        exc = retry_state.outcome.exception() if retry_state.outcome else None
        if isinstance(exc, _RetryableHTTPStatusError) and exc.retry_after is not None:
            return exc.retry_after
        return float(self._fallback(retry_state))


def build_http_client(timeout: float = 30.0, read_timeout: float = 60.0) -> httpx.Client:
    """Create a configured httpx.Client with timeouts, User-Agent, and redirect handling."""
    http_timeout = httpx.Timeout(timeout, connect=10.0, read=read_timeout)
    return httpx.Client(
        timeout=http_timeout,
        headers={"User-Agent": DEFAULT_USER_AGENT},
        follow_redirects=True,
    )


def fetch_with_retry(
    client: httpx.Client,
    method: str,
    url: str,
    *,
    params: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    json: Any = None,
    data: Any = None,
    max_attempts: int = 5,
) -> httpx.Response:
    """Execute an HTTP request with tenacity retries on TransportError and 429/502/503/504."""
    if max_attempts < 1:
        raise ValueError(f"max_attempts must be >= 1, got {max_attempts}")

    retrying = Retrying(
        stop=stop_after_attempt(max_attempts),
        wait=_RetryAfterOrExponentialWait(initial=1.0, max_wait=30.0),
        retry=retry_if_exception_type((httpx.TransportError, _RetryableHTTPStatusError)),
        reraise=True,
    )

    try:
        for attempt in retrying:
            with attempt:
                response = client.request(
                    method,
                    url,
                    params=params,
                    headers=headers,
                    json=json,
                    data=data,
                )
                if response.status_code in RETRYABLE_STATUS_CODES:
                    raise _RetryableHTTPStatusError(
                        response=response,
                        retry_after=_parse_retry_after(response),
                    )
                response.raise_for_status()
                return response
    except _RetryableHTTPStatusError as exc:
        exc.response.raise_for_status()

    raise RuntimeError("Unreachable retry state in fetch_with_retry")  # pragma: no cover


def atomic_write_bytes(path: Path, data: bytes) -> Path:
    """Atomically write bytes to path via a sibling .tmp file and os.replace()."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    try:
        with open(tmp_path, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return path


def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> Path:
    """Atomically write UTF-8 text to path via a sibling .tmp file and os.replace()."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    try:
        with open(tmp_path, "w", encoding=encoding) as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return path


def stream_download_atomic(
    client: httpx.Client,
    url: str,
    dest_path: Path,
    *,
    force: bool = False,
    params: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    max_attempts: int = 5,
) -> Path:
    """Stream-download a URL atomically to dest_path, skipping existing non-empty files."""
    if dest_path.exists() and dest_path.stat().st_size > 0 and not force:
        return dest_path
    if max_attempts < 1:
        raise ValueError(f"max_attempts must be >= 1, got {max_attempts}")

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_name(f"{dest_path.name}.tmp")

    retrying = Retrying(
        stop=stop_after_attempt(max_attempts),
        wait=_RetryAfterOrExponentialWait(initial=1.0, max_wait=30.0),
        retry=retry_if_exception_type((httpx.TransportError, _RetryableHTTPStatusError)),
        reraise=True,
    )

    try:
        for attempt in retrying:
            with attempt:
                try:
                    with client.stream("GET", url, params=params, headers=headers) as response:
                        if response.status_code in RETRYABLE_STATUS_CODES:
                            raise _RetryableHTTPStatusError(
                                response=response,
                                retry_after=_parse_retry_after(response),
                            )
                        response.raise_for_status()
                        with open(tmp_path, "wb") as handle:
                            for chunk in response.iter_bytes(chunk_size=_STREAM_CHUNK_SIZE):
                                if chunk:
                                    handle.write(chunk)
                            handle.flush()
                            os.fsync(handle.fileno())
                    os.replace(tmp_path, dest_path)
                    return dest_path
                finally:
                    tmp_path.unlink(missing_ok=True)
    except _RetryableHTTPStatusError as exc:
        exc.response.raise_for_status()

    raise RuntimeError("Unreachable retry state in stream_download_atomic")  # pragma: no cover
