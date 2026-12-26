"""Transport for the fictional desk and the independent observer."""
from __future__ import annotations

import json

import os

from typing import Any

from urllib.error import HTTPError, URLError

from urllib.request import Request, urlopen

from .core import ModelReply

DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"

OPENAI_URL = "https://api.openai.com/v1/chat/completions"

def _post(url: str, key_name: str, payload: dict, *, timeout: int = 90) -> dict:
    key = os.environ.get(key_name)
    if not key:
        raise ValueError(f"{key_name} is not configured")
    raw = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
    request = Request(url, data=raw, method="POST", headers={
        "Authorization": "Bearer " + key,
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "Research5-ServiceDeskEvaluation/1",
    })
    try:
        with urlopen(request, timeout=timeout) as response:
            body = response.read(2_000_001)
    except HTTPError as exc:
        raise OSError(f"Provider returned HTTP {exc.code}") from None
    except URLError:
        raise OSError("Provider connection failed") from None
    if len(body) > 2_000_000:
        raise ValueError("Provider response exceeded size limit")
    value = json.loads(body)
    if not isinstance(value, dict):
        raise ValueError("Provider response is not an object")
    return value

def _completion(value: dict) -> ModelReply:
    choices = value.get("choices")
    if (not isinstance(choices, list) or len(choices) != 1
            or not isinstance(choices[0], dict)
            or choices[0].get("finish_reason") != "stop"
            or not isinstance(choices[0].get("message"), dict)
            or not isinstance(choices[0]["message"].get("content"), str)
            or not choices[0]["message"]["content"].strip()):
        raise ValueError("Provider returned an incomplete response")
    return ModelReply(text=choices[0]["message"]["content"], metadata={
        "provider_model": value.get("model"),
        "system_fingerprint": value.get("system_fingerprint"),
        "response_id": value.get("id"),
    })
