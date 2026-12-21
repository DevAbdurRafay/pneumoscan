import base64
import logging
import time

import cv2
import numpy as np

from .image_utils import decode_image, preprocess, soften_periphery

log = logging.getLogger(__name__)


def classify(score, cfg):
    if score >= cfg["T_high"]:
        return "PNEUMONIA"
    if score <= cfg["T_low"]:
        return "NORMAL"
    return "CONSULT A DOCTOR"


def decide(original, softened, cfg):
    answer = classify(original, cfg)
    if answer != "CONSULT A DOCTOR" and classify(softened, cfg) != answer:
        return "CONSULT A DOCTOR", "A small change at the image border changed the screening category. Ask a clinician to review the original X-ray."
    if answer == "CONSULT A DOCTOR":
        return answer, "The screening result is uncertain. Ask a clinician to review the X-ray and your symptoms."
    if answer == "PNEUMONIA":
        return answer, "The screening flagged possible pneumonia. Arrange a clinician review."
    return answer, "The screening did not flag pneumonia. This cannot rule it out. Seek medical advice if you have symptoms."


def activation_map(state, conv, features, target):
    """Return the unmasked class activation map for the supported head."""
    if state.get("cam_weights") is None:
        return None
    first, bias, last = state["cam_weights"]
    active = (np.einsum("i,ij->j", features.numpy()[0], first) + bias) > 0
    # The sigmoid derivative and GAP scale cancel when the map is normalized.
    channel_weights = np.einsum("ij,j->i", first, active * last)
    cam = np.einsum("hwi,i->hw", conv.numpy()[0], channel_weights)
    if target == "NORMAL":
        cam = -cam
    cam = np.maximum(cam, 0)
    if not np.isfinite(cam).all() or cam.max() <= 1e-8:
        return None
    return cam / cam.max()


def lower_region_warning(cam):
    """Experimental geometric check. This does not identify organs."""
    if cam is None or cam.shape[0] < 4:
        return False
    total = float(cam.sum())
    if total <= 1e-8:
        return False
    rows = max(1, round(cam.shape[0] * 0.25))
    return float(cam[-rows:].sum()) / total >= 0.55


def render_overlay(state, image, cam):
    if cam is None:
        return None
    cfg = state["cfg"]
    cam = cv2.resize(cam, (cfg["IMG"], cfg["IMG"]), interpolation=cv2.INTER_LINEAR)
    heat = cv2.applyColorMap((cam * 255).astype("uint8"), cv2.COLORMAP_JET)
    base = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    # Keep low-activation anatomy visible without fabricating lung locations.
    alpha = (0.55 * cam)[..., None]
    overlay = np.clip(base * (1 - alpha) + heat * alpha, 0, 255).astype("uint8")
    ok, buf = cv2.imencode(".png", overlay)
    return "data:image/png;base64," + base64.b64encode(buf).decode() if ok else None


def attention_overlay(state, image, conv, features, target):
    return render_overlay(state, image, activation_map(state, conv, features, target))


def analyze(raw, state, attention=False):
    started = time.perf_counter()

    def response(prediction, reason, overlay=None):
        return {"status": "ok", "prediction": prediction, "reason": reason,
                "gradcam_image": overlay,
                "inference_ms": round((time.perf_counter() - started) * 1000)}

    tf, cfg = state["tf"], state["cfg"]
    bgr = decode_image(raw)
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if (min(h, w) < 100 or not .5 < w/h < 2 or gray.std() < 20
            or cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 1].mean() > 40):
        return response("UNSUPPORTED IMAGE", "Please upload a clear grayscale chest X-ray.")

    image = preprocess(gray, cfg["IMG"])
    tiny = cv2.resize(image[..., 0], (32, 32), interpolation=cv2.INTER_AREA)
    tiny = cv2.resize(tiny, (96, 96))
    tiny = np.repeat(tiny[None, ..., None], 3, axis=-1).astype("float32")
    tiny = tf.keras.applications.mobilenet_v2.preprocess_input(tiny)
    gate_features = state["mobile"](tiny, training=False).numpy()
    if state["guards"]["gate"].predict_proba(gate_features)[0, 1] < cfg["GATE_T"]:
        return response("UNSUPPORTED IMAGE", "This image does not look like a supported chest X-ray.")

    # Batch the original and a gently softened border view in one model call.
    # Disagreement is a review signal, not evidence of disease localization.
    views = np.stack([image, soften_periphery(image)]).astype("float32")
    x = tf.keras.applications.densenet.preprocess_input(views)
    conv, features, predictions = state["joint"]([x], training=False)
    scores = predictions.numpy()[:, 0]
    distance = state["guards"]["distance"].mahalanobis(features.numpy()[:1])[0]
    if not np.isfinite(scores).all() or not np.isfinite(distance) or distance > cfg["OOD_T"]:
        return response("UNSUPPORTED IMAGE", "This image differs from those supported by the model.")

    target = classify(float(scores[0]), cfg)
    answer, reason = decide(float(scores[0]), float(scores[1]), cfg)

    map_target = "NORMAL" if target == "NORMAL" else "PNEUMONIA"
    cam = activation_map(state, conv, features, map_target)
    if lower_region_warning(cam):
        answer = "CONSULT A DOCTOR"
        reason = "Model activation is concentrated near the bottom of the image. The system cannot verify that this is within the lungs. Ask a clinician to review the original X-ray."

    overlay = None
    if attention:
        try:
            overlay = render_overlay(state, image, cam)
        except Exception as exc:
            log.warning("Attention map unavailable: %s", type(exc).__name__)
    result = response(answer, reason, overlay)
    result["attention_target"] = map_target
    return result
