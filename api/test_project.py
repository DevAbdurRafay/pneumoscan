import os
import unittest
from unittest.mock import patch

import httpx
from api.chatbot_router import chat, ProviderResponseError, ProviderUnavailable


def success(text="Demo reply"):
    return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})


class RouterTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {
            "GROQ_API_KEY": "test-groq", "GEMINI_API_KEY": "test-gemini"
        })
        self.env.start()
        self.addCleanup(self.env.stop)
        self.history = [{"role": "user", "content": "Explain pneumonia briefly"}]

    async def test_primary_success(self):
        calls = []
        def handler(request):
            calls.append(request.url.host)
            return success()
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            result = await chat(self.history, client=client)
        self.assertEqual(result.provider, "groq")
        self.assertEqual(calls, ["api.groq.com"])

    async def test_timeout_falls_back(self):
        def handler(request):
            if request.url.host == "api.groq.com":
                raise httpx.ReadTimeout("test", request=request)
            return success("Gemini demo")
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            result = await chat(self.history, client=client)
        self.assertEqual((result.provider, result.text), ("gemini", "the assistant service demo"))

    async def test_rate_limit_falls_back(self):
        def handler(request):
            return httpx.Response(429) if request.url.host == "api.groq.com" else success()
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            self.assertEqual((await chat(self.history, client=client)).provider, "gemini")

    async def test_auth_error_does_not_fall_back(self):
        calls = []
        def handler(request):
            calls.append(request.url.host)
            return httpx.Response(401)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with self.assertRaises(ProviderResponseError):
                await chat(self.history, client=client)
        self.assertEqual(len(calls), 1)

    async def test_both_unavailable(self):
        async with httpx.AsyncClient(transport=httpx.MockTransport(
            lambda request: httpx.Response(503)
        )) as client:
            with self.assertRaises(ProviderUnavailable):
                await chat(self.history, client=client)


import unittest

import base64
import cv2
import numpy as np

from api.model_service import soften_periphery
from api.model_service import attention_overlay, decide, lower_region_warning


class ScreeningTests(unittest.TestCase):
    cfg = {"T_low": 0.11, "T_high": 0.50}

    def test_border_softening_preserves_center(self):
        image = np.full((224, 224, 3), 240, dtype=np.uint8)
        softened = soften_periphery(image)
        np.testing.assert_array_equal(softened[112, 112], image[112, 112])
        self.assertLess(softened[0, 0, 0], image[0, 0, 0])

    def test_disagreement_requires_review(self):
        self.assertEqual(decide(0.08, 0.7, self.cfg)[0], "CONSULT A DOCTOR")
        self.assertEqual(decide(0.8, 0.3, self.cfg)[0], "CONSULT A DOCTOR")

    def test_agreement_preserves_original_class(self):
        self.assertEqual(decide(0.08, 0.09, self.cfg)[0], "NORMAL")
        self.assertEqual(decide(0.8, 0.7, self.cfg)[0], "PNEUMONIA")
        self.assertEqual(decide(0.3, 0.7, self.cfg)[0], "CONSULT A DOCTOR")

    def test_lower_region_warning_is_geometric(self):
        cam = np.zeros((7, 7), dtype=np.float32)
        self.assertFalse(lower_region_warning(None))
        self.assertFalse(lower_region_warning(cam))
        cam[-1, 2:5] = 1
        self.assertTrue(lower_region_warning(cam))
        cam[:] = 0
        cam[2, 2:5] = 1
        self.assertFalse(lower_region_warning(cam))

    def test_class_specific_map(self):
        class Tensor:
            def __init__(self, value):
                self.value = np.asarray(value)

            def numpy(self):
                return self.value

        state = {"cfg": {"IMG": 8}, "cam_weights": (
            np.array([[1., -1.], [0., 0.]]), np.zeros(2), np.array([1., 1.]))}
        conv = Tensor([[[[2., 0.], [0., 2.]], [[1., 0.], [0., 1.]]]])
        features = Tensor([[1., 1.]])
        # Use an active ReLU head with opposite channel contributions.
        state["cam_weights"] = (np.eye(2), np.ones(2), np.array([1., -1.]))
        image = np.full((8, 8, 3), 100, dtype=np.uint8)
        positive = attention_overlay(state, image, conv, features, "PNEUMONIA")
        negative = attention_overlay(state, image, conv, features, "NORMAL")
        self.assertNotEqual(positive, negative)
        for value in (positive, negative):
            raw = base64.b64decode(value.split(",")[1])
            self.assertIsNotNone(cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR))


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
        from api.index import app

        async def fake_review(raw, message, history, screening):
            self.assertTrue(raw)
            self.assertEqual(screening, "CONSULT A DOCTOR")
            return "Please ask a clinician."

        with patch("api.index.visual_chat", fake_review):
            client = TestClient(app)
            response = client.post("/api/chat/image",
                files={"file": ("scan.png", sample_image(), "image/png")},
                data={"message": "Explain this", "history": "[]",
                      "screening": "CONSULT A DOCTOR", "share_image": "true"})
        self.assertEqual(response.status_code, 200)
        self.assertIn("clinician", response.json()["reply"])


if __name__ == "__main__":
    unittest.main()
