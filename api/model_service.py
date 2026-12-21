import base64
import io
import logging
import time

import cv2
import numpy as np
from PIL import Image

class InvalidImage(ValueError):
    pass


def decode_image(raw):
    try:
        with Image.open(io.BytesIO(raw)) as image:
            if image.format not in ("JPEG", "PNG") or image.width * image.height > 16000000:
                raise InvalidImage("Unsupported image")
            rgb = np.asarray(image.convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except (OSError, ValueError, Image.DecompressionBombError, cv2.error) as exc:
        raise InvalidImage("Unable to read image") from exc


def preprocess(gray, size):
    rows = np.where(gray.mean(axis=1) < 240)[0]
    cols = np.where(gray.mean(axis=0) < 240)[0]
    if len(rows) >= 50 and len(cols) >= 50:
        crop = gray[rows[0]:rows[-1]+1, cols[0]:cols[-1]+1]
        if crop.size >= .6 * gray.size:
            gray = crop
    gray = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    gray = cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8)).apply(gray)
    return np.repeat(gray[..., None], 3, axis=-1)


def soften_periphery(image):
    """Create a sensitivity-test view while preserving the central chest.

    This geometric border test is not a lung segmentation mask.
    """
    h, w = image.shape[:2]
    y, x = np.ogrid[:h, :w]
    distance = np.minimum(np.minimum(x / max(w - 1, 1), (w - 1 - x) / max(w - 1, 1)),
                          np.minimum(y / max(h - 1, 1), (h - 1 - y) / max(h - 1, 1)))
    weight = np.clip(1 - distance / 0.08, 0, 1)[..., None] * 0.6
    return np.rint(image * (1 - weight) + 127 * weight).astype(np.uint8)

log = logging.getLogger(__name__)


def dense_preprocess(image):
    """Match Keras DenseNet's default torch preprocessing."""
    x = np.asarray(image, dtype=np.float32).copy()
    x /= 255.0
    x -= np.array([0.485, 0.456, 0.406], dtype=np.float32)
    x /= np.array([0.229, 0.224, 0.225], dtype=np.float32)
    return x


def mobile_preprocess(image):
    x = np.asarray(image, dtype=np.float32).copy()
    x /= 127.5
    return x - 1.0


def as_array(value):
    return value.numpy() if hasattr(value, "numpy") else np.asarray(value)


class LiteModel:
    """A reusable CPU interpreter. Callers serialize inference with the app lock."""

    def __init__(self, path):
        from ai_edge_litert.interpreter import Interpreter

        self.interpreter = Interpreter(model_path=str(path), num_threads=2)
        self.interpreter.allocate_tensors()

    def __call__(self, image):
        x = np.asarray(image, dtype=np.float32)
        info = self.interpreter.get_input_details()[0]
        if tuple(info["shape"]) != x.shape:
            self.interpreter.resize_tensor_input(info["index"], x.shape, strict=True)
            self.interpreter.allocate_tensors()
            info = self.interpreter.get_input_details()[0]
        self.interpreter.set_tensor(info["index"], x)
        self.interpreter.invoke()
        return [self.interpreter.get_tensor(out["index"])
                for out in self.interpreter.get_output_details()]


def classifier_outputs(model, image):
    outputs = model(image)
    conv = next(x for x in outputs if x.ndim == 4)
    features = next(x for x in outputs if x.ndim == 2 and x.shape[-1] > 1)
    scores = next(x for x in outputs if x.ndim == 2 and x.shape[-1] == 1)
    return conv, features, scores


def gate_probability(features, weights):
    logit = (features @ weights["gate_coef"].T + weights["gate_intercept"])[0, 0]
    return float(1.0 / (1.0 + np.exp(-np.clip(logit, -700, 700))))


def feature_distance(features, weights):
    centered = features[0] - weights["distance_mean"]
    return float((centered @ weights["distance_precision"]) @ centered)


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
    active = (np.einsum("i,ij->j", as_array(features)[0], first) + bias) > 0
    # The sigmoid derivative and GAP scale cancel when the map is normalized.
    channel_weights = np.einsum("ij,j->i", first, active * last)
    cam = np.einsum("hwi,i->hw", as_array(conv)[0], channel_weights)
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

    cfg = state["cfg"]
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
    tiny = mobile_preprocess(tiny)
    gate_features = state["mobile"](tiny)[0]
    if gate_probability(gate_features, state["weights"]) < cfg["GATE_T"]:
        return response("UNSUPPORTED IMAGE", "This image does not look like a supported chest X-ray.")

    # Batch the original and a gently softened border view in one model call.
    # Disagreement is a review signal, not evidence of disease localization.
    views = np.stack([image, soften_periphery(image)]).astype("float32")
    x = dense_preprocess(views)
    conv, features, predictions = classifier_outputs(state["joint"], x)
    scores = predictions[:, 0]
    distance = feature_distance(features, state["weights"])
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
