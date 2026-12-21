import json
import logging
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import cv2
import joblib
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from .model_service import InvalidImage

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault('KERAS_HOME', str(ROOT / '.cache' / 'keras'))
load_dotenv(ROOT / ".env")
MAX_BYTES = 10 * 1024 * 1024
log = logging.getLogger(__name__)
lock = threading.Lock()
state = {}


def load_model():
    import tensorflow as tf
    from tensorflow.keras.applications import MobileNetV2
    cfg = json.loads((ROOT / "model/settings.json").read_text())
    model = tf.keras.models.load_model(ROOT / "model/pneumonia_model.keras", compile=False)
    guards = joblib.load(ROOT / "model/guards.joblib")
    if tuple(model.input_shape[1:]) != (cfg["IMG"], cfg["IMG"], 3) or model.output_shape[-1] != 1:
        raise ValueError("Unexpected model shape")
    if not 0 <= cfg["T_low"] <= cfg["T_high"] <= 1:
        raise ValueError("Invalid thresholds")
    if not all(k in guards for k in ("gate", "distance")):
        raise ValueError("Missing model guards")
    features = model.get_layer("gap")
    conv = model.layers[model.layers.index(features) - 1]
    joint = tf.keras.Model(model.inputs, [conv.output, features.output, model.output])
    cam_weights = None
    # This model uses GAP, a ReLU Dense layer, then a sigmoid Dense layer.
    # Cache the head weights for a fast, gradient-equivalent Grad-CAM.
    layers = model.layers[model.layers.index(features) + 1:]
    dense = [layer for layer in layers if isinstance(layer, tf.keras.layers.Dense)]
    if (isinstance(features, tf.keras.layers.GlobalAveragePooling2D)
            and all(isinstance(layer, (tf.keras.layers.Dense, tf.keras.layers.Dropout)) for layer in layers)
            and len(dense) == 2 and dense[0].activation.__name__ == "relu"
            and dense[1].activation.__name__ == "sigmoid"):
        first, bias = dense[0].get_weights()
        last, _ = dense[1].get_weights()
        cam_weights = (first, bias, last[:, 0])
    # The original gate uses these ImageNet features.
    mobile = MobileNetV2(weights=str(ROOT / 'model/mobilenet_v2_96_no_top.h5'), include_top=False, pooling="avg",
                         input_shape=(96, 96, 3))
    state.update(tf=tf, cfg=cfg, model=model, guards=guards, joint=joint,
                 cam_weights=cam_weights, mobile=mobile)


@asynccontextmanager
async def lifespan(app):
    load_model()
    yield
    state.clear()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


class RequestLimits:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http' or scope['method'] != 'POST':
            return await self.app(scope, receive, send)
        headers = dict(scope['headers'])
        origin = headers.get(b'origin')
        host = headers.get(b'host', b'')
        if origin and origin != scope['scheme'].encode() + b'://' + host:
            return await JSONResponse({'detail': 'Origin rejected'}, 403)(scope, receive, send)
        limit = MAX_BYTES + 65536 if scope['path'] in ('/api/predict', '/api/chat/image') else 65536
        body = bytearray()
        while True:
            message = await receive()
            if message['type'] == 'http.disconnect':
                return
            body.extend(message.get('body', b''))
            if len(body) > limit:
                return await JSONResponse({'detail': 'Request too large'}, 413)(scope, receive, send)
            if not message.get('more_body', False):
                break
        delivered = False
        async def replay():
            nonlocal delivered
            if delivered:
                return await receive()
            delivered = True
            return {'type': 'http.request', 'body': bytes(body), 'more_body': False}
        await self.app(scope, replay, send)


app.add_middleware(RequestLimits)


@app.middleware("http")
async def security_headers(request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = "no-store"
    response.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' data: blob:; style-src 'self'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'"
    return response


from .model_service import analyze


@app.get("/api/health")
def health():
    return {"status": "ok", "model_loaded": bool(state),
            "device": "GPU" if state and state["tf"].config.list_physical_devices("GPU") else "CPU",
            "chat": {"groq": bool(os.getenv("GROQ_API_KEY")), "gemini": bool(os.getenv("GEMINI_API_KEY"))}}


@app.get("/api/config")
def config():
    return {"max_bytes": MAX_BYTES, "formats": ["JPEG", "PNG"], "attention_map": True,
            "limitations": ["Educational screening only", "Clinical review required"]}


@app.post("/api/predict")
def predict(file: UploadFile = File(...), attention: bool = True):
    raw = file.file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "Image exceeds 10 MB.")
    if not lock.acquire(blocking=False):
        raise HTTPException(503, "Screening is busy. Please try again shortly.")
    try:
        return analyze(raw, state, attention=attention)
    except InvalidImage:
        raise HTTPException(400, "Unable to read this image.")
    except Exception as exc:
        log.error("Screening failed: %s", type(exc).__name__)
        raise HTTPException(503, "Screening is currently unavailable.")
    finally:
        lock.release()

from pydantic import BaseModel, Field
from .chatbot_router import chat, ProviderUnavailable, ProviderResponseError
from .chatbot_router import emergency_notice


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1500)
    history: list[dict] = Field(default_factory=list, max_length=12)
    screening: Literal["NORMAL", "PNEUMONIA", "CONSULT A DOCTOR", "UNSUPPORTED IMAGE"] | None = None


@app.post("/api/chat")
async def chat_endpoint(body: ChatRequest):
    notice = emergency_notice(body.message, body.history)
    if notice:
        return {"reply": notice, "emergency": True, "provider": "safety"}
    try:
        reply = await chat(body.history + [{"role": "user", "content": body.message}],
                           screening=body.screening)
        return {"reply": reply.text, "emergency": False, "provider": reply.provider}
    except ValueError:
        raise HTTPException(400, "Invalid conversation.")
    except (ProviderUnavailable, ProviderResponseError):
        raise HTTPException(503, "Assistant is temporarily unavailable.")


from .visual_chat import VisualChatError, visual_chat


@app.post("/api/chat/image")
async def chat_image_endpoint(file: UploadFile = File(...), message: str = Form(...),
                              history: str = Form("[]"), screening: str = Form(""),
                              share_image: bool = Form(False)):
    if not share_image:
        raise HTTPException(400, "Image sharing must be explicitly selected.")
    if not 1 <= len(message.strip()) <= 1500:
        raise HTTPException(400, "Invalid message.")
    try:
        previous = json.loads(history)
        if not isinstance(previous, list) or len(previous) > 12:
            raise ValueError()
        if screening not in ("", "NORMAL", "PNEUMONIA", "CONSULT A DOCTOR", "UNSUPPORTED IMAGE"):
            raise ValueError()
    except (ValueError, TypeError):
        raise HTTPException(400, "Invalid conversation.")
    notice = emergency_notice(message, previous)
    if notice:
        return {"reply": notice, "emergency": True}
    raw = await file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "Image exceeds 10 MB.")
    try:
        reply = await visual_chat(raw, message, previous, screening or None)
        return {"reply": reply, "emergency": False}
    except ValueError:
        raise HTTPException(400, "Unable to read image or conversation.")
    except VisualChatError as exc:
        messages = {
            "not_configured": "Image review is not configured.",
            "configuration": "Image review needs an updated service configuration.",
            "model_unavailable": "No configured image model is available.",
            "quota": "Image review has reached its current usage limit. Try again later.",
            "timeout": "Image review timed out. Please try again.",
            "unavailable": "Image review is temporarily unavailable. Please try again.",
        }
        raise HTTPException(503, messages.get(exc.code, messages["unavailable"]))
    except (ProviderUnavailable, ProviderResponseError):
        raise HTTPException(503, "Visual review is currently unavailable.")


app.mount("/", StaticFiles(directory=ROOT / "public", html=True), name="public")
