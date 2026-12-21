import os
import unittest
from unittest.mock import patch

import httpx
from chatbot_router import chat, ProviderResponseError, ProviderUnavailable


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


if __name__ == "__main__":
    unittest.main()
