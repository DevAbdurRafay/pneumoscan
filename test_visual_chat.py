import json
import os
import unittest
from unittest.mock import patch

import cv2
import httpx
import numpy as np

from api.chatbot_router import ProviderUnavailable, screening_context
from api.visual_chat import prepare_image, visual_chat


def sample_image():
    ok, data = cv2.imencode(".png", np.full((120, 100, 3), 128, np.uint8))
    assert ok
    return data.tobytes()


class VisualChatTests(unittest.IsolatedAsyncioTestCase):
    def test_summary_and_image(self):
        self.assertIn("clinical review", screening_context("CONSULT A DOCTOR"))
        self.assertEqual(screening_context(None), "")
        self.assertTrue(prepare_image(sample_image()))

    async def test_explicit_visual_request(self):
        def handler(request):
            payload = json.loads(request.content)
            image = payload["contents"][-1]["parts"][1]["inlineData"]
            self.assertEqual(image["mimeType"], "image/jpeg")
            self.assertTrue(image["data"])
            self.assertIn("clinical review", payload["systemInstruction"]["parts"][0]["text"])
            return httpx.Response(200, json={"candidates": [{"content": {
                "parts": [{"text": "Please ask a clinician to review the X-ray."}]}}]})

        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                reply = await visual_chat(sample_image(), "Explain this", [],
                                          "CONSULT A DOCTOR", client=client)
        self.assertIn("clinician", reply)

    async def test_missing_key(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
            with self.assertRaises(ProviderUnavailable):
                await visual_chat(sample_image(), "Explain", [])

    async def test_missing_model_falls_back(self):
        calls = []

        def handler(request):
            calls.append(request.url.path)
            if "first-model" in request.url.path:
                return httpx.Response(404)
            return httpx.Response(200, json={"candidates": [{"content": {
                "parts": [{"text": "Please consult a clinician."}]}}]})

        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key", "VISION_MODEL": "first-model",
                                     "GEMINI_MODEL": "second-model"}):
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
                reply = await visual_chat(sample_image(), "Explain", [], client=client)
        self.assertEqual(len(calls), 2)
        self.assertIn("clinician", reply)

    async def test_quota_has_clear_error(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key", "VISION_MODEL": "test-model"}):
            async with httpx.AsyncClient(transport=httpx.MockTransport(
                    lambda request: httpx.Response(429))) as client:
                with self.assertRaises(ProviderUnavailable) as error:
                    await visual_chat(sample_image(), "Explain", [], client=client)
        self.assertEqual(error.exception.code, "quota")

    def test_image_endpoint_multipart(self):
        from fastapi.testclient import TestClient
        from api.predictions import app

        async def fake_review(raw, message, history, screening):
            self.assertTrue(raw)
            self.assertEqual(screening, "CONSULT A DOCTOR")
            return "Please ask a clinician."

        with patch("api.predictions.visual_chat", fake_review):
            client = TestClient(app)
            response = client.post("/api/chat/image",
                files={"file": ("scan.png", sample_image(), "image/png")},
                data={"message": "Explain this", "history": "[]",
                      "screening": "CONSULT A DOCTOR", "share_image": "true"})
        self.assertEqual(response.status_code, 200)
        self.assertIn("clinician", response.json()["reply"])


if __name__ == "__main__":
    unittest.main()
