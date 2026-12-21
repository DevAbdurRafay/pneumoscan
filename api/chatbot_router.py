"""Educational chatbot router. Python 3.11+, dependency: httpx.

Use fictional, non-sensitive demo conversations. Keys stay on the backend.
No live provider calls occur until chat() is called.
"""
import asyncio
import os
from dataclasses import dataclass

import httpx
from .chat_prompts import SYSTEM
from .chat_safety import safe_reply


@dataclass(frozen=True)
class Reply:
    text: str
    provider: str


class ProviderUnavailable(RuntimeError):
    pass


class ProviderResponseError(RuntimeError):
    pass


SCREENING_SUMMARIES = {
    "NORMAL": "The screening did not flag pneumonia.",
    "PNEUMONIA": "The screening flagged possible pneumonia.",
    "CONSULT A DOCTOR": "The screening recommended clinical review.",
    "UNSUPPORTED IMAGE": "The screening could not support this image.",
}


def screening_context(category):
    summary = SCREENING_SUMMARIES.get(category)
    if not summary:
        return ""
    return ("User supplied screening summary: " + summary +
            " This is educational and cannot diagnose or rule out pneumonia.")


async def _request(client, url, key, model, messages, timeout):
    try:
        # Bound total request time as well as individual network operations.
        response = await asyncio.wait_for(
            client.post(
                url,
                headers={"Authorization": f"Bearer {key}"},
                json={"model": model, "messages": messages, "stream": False,
                      "temperature": 0.3, "max_tokens": 500},
                timeout=timeout,
            ),
            timeout=timeout,
        )
    except (TimeoutError, httpx.TimeoutException, httpx.NetworkError,
            httpx.RemoteProtocolError) as exc:
        raise ProviderUnavailable("Network or timeout") from exc
    if response.status_code in (408, 429, 500, 502, 503, 504):
        raise ProviderUnavailable(f"HTTP {response.status_code}")
    if response.is_error:
        # Do not expose response bodies, which may contain private text.
        raise ProviderResponseError(f"Provider returned HTTP {response.status_code}")
    try:
        message = response.json()["choices"][0]["message"]
        text = message.get("content")
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise ProviderResponseError("Invalid provider response") from exc
    if not isinstance(text, str) or not text.strip():
        # Do not route around a refusal or safety block.
        raise ProviderResponseError("Provider returned no usable text")
    return text.strip()


async def chat(history, *, client=None, timeout=8.0, screening=None):
    """Accept chronological user/assistant text messages, ending with a user.

    The caller must disclose external processing. No automatic retry on
    authentication errors or refusals.
    An injected httpx.AsyncClient is useful for testing.
    """
    if not isinstance(history, list) or not history or len(history) > 20:
        raise ValueError("Provide 1–20 text messages")
    for item in history:
        if (not isinstance(item, dict) or item.get("role") not in ("user", "assistant")
                or not isinstance(item.get("content"), str)
                or not item["content"].strip() or len(item["content"]) > 4000):
            raise ValueError("Invalid message")
    if history[-1]["role"] != "user":
        raise ValueError("Last message must be from the user")
    context = screening_context(screening)
    messages = [{"role": "system", "content": SYSTEM + ("\n" + context if context else "")}] + [
        {"role": m["role"], "content": m["content"]} for m in history
    ]
    providers = [
        ("groq", "https://api.groq.com/openai/v1/chat/completions",
         os.getenv("GROQ_API_KEY"), os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")),
        ("gemini", "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
         os.getenv("GEMINI_API_KEY"), os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")),
    ]

    async def route(http):
        for name, url, key, model in providers:
            if not key:
                continue
            try:
                return Reply(safe_reply(await _request(http, url, key, model, messages, timeout),
                                        history[-1]["content"]), name)
            except ProviderUnavailable:
                continue
        raise ProviderUnavailable("No configured provider is currently available")

    if client is not None:
        return await route(client)
    async with httpx.AsyncClient() as http:
        return await route(http)
