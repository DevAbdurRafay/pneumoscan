"""Optional image context for educational chat. Requires an explicit user action."""
import asyncio
import base64
import os

import cv2
import httpx

from .chat_prompts import SYSTEM
from .chat_safety import safe_reply
from .chatbot_router import ProviderUnavailable, ProviderResponseError, screening_context
from .image_utils import decode_image


class VisualChatError(ProviderUnavailable):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


def prepare_image(raw):
    image = decode_image(raw)
    h, w = image.shape[:2]
    if max(h, w) > 1280:
        scale = 1280 / max(h, w)
        image = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))),
                           interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise ValueError("Unable to prepare image")
    return base64.b64encode(encoded).decode("ascii")


async def visual_chat(raw, message, history, screening=None, *, client=None):
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise VisualChatError("not_configured")
    if len(history) > 12 or not all(
        isinstance(item, dict) and item.get("role") in ("user", "assistant")
        and isinstance(item.get("content"), str) and 0 < len(item["content"]) <= 4000
        for item in history
    ):
        raise ValueError("Invalid conversation")
    image = prepare_image(raw)
    parts = [{"role": "model" if item["role"] == "assistant" else "user",
              "parts": [{"text": item["content"]}]} for item in history]
    parts.append({"role": "user", "parts": [
        {"text": message},
        {"inlineData": {"mimeType": "image/jpeg", "data": image}},
    ]})
    models = list(dict.fromkeys(filter(None, (
        os.getenv("VISION_MODEL"),
        os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
    ))))
    if not models or any(
        any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-._" for c in model)
        for model in models
    ):
        raise VisualChatError("model_unavailable")
    payload = {
        "systemInstruction": {"parts": [{"text": SYSTEM + "\n" + screening_context(screening)}]},
        "contents": parts,
        "generationConfig": {"temperature": 0.3, "maxOutputTokens": 600},
    }

    async def request(http):
        for model in models:
            try:
                response = await asyncio.wait_for(http.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                    headers={"x-goog-api-key": key}, json=payload, timeout=15.0), timeout=15.0)
            except (TimeoutError, httpx.HTTPError) as exc:
                raise VisualChatError("timeout") from exc
            if response.status_code == 404:
                continue
            if response.status_code == 429:
                raise VisualChatError("quota")
            if response.status_code in (401, 403):
                raise VisualChatError("configuration")
            if response.is_error:
                raise VisualChatError("unavailable")
            try:
                parts = response.json()["candidates"][0]["content"]["parts"]
                text = " ".join(p["text"] for p in parts if isinstance(p, dict)
                                and isinstance(p.get("text"), str) and not p.get("thought"))
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                raise ProviderResponseError("Invalid visual response") from exc
            if not text.strip():
                raise ProviderResponseError("No visual response")
            return safe_reply(text.strip(), message)
        raise VisualChatError("model_unavailable")

    if client is not None:
        return await request(client)
    async with httpx.AsyncClient() as http:
        return await request(http)
