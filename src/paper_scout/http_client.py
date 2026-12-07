from __future__ import annotations

import time
from typing import Any

import httpx

from .config import HTTP_RETRIES, HTTP_TIMEOUT_SECONDS, USER_AGENT

HEADERS = {"User-Agent": USER_AGENT, "Accept": "*/*"}


class RemoteError(RuntimeError):
    pass


def request(method: str, url: str, **kwargs: Any) -> httpx.Response:
    headers = dict(HEADERS)
    headers.update(kwargs.pop("headers", {}) or {})
    last: Exception | None = None
    for attempt in range(HTTP_RETRIES + 1):
        try:
            response = httpx.request(
                method,
                url,
                headers=headers,
                timeout=HTTP_TIMEOUT_SECONDS,
                follow_redirects=True,
                **kwargs,
            )
            if response.status_code in {429, 500, 502, 503, 504} and attempt < HTTP_RETRIES:
                time.sleep(1.5 * (attempt + 1))
                continue
            return response
        except (httpx.TimeoutException, httpx.NetworkError) as exc:
            last = exc
            if attempt < HTTP_RETRIES:
                time.sleep(1.5 * (attempt + 1))
                continue
    raise RemoteError(str(last) if last else f"request failed: {url}")


def get(url: str, **kwargs: Any) -> httpx.Response:
    response = request("GET", url, **kwargs)
    if response.status_code == 404:
        raise RemoteError(f"页面尚未发布或不存在：{url}")
    response.raise_for_status()
    return response
