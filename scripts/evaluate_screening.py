"""Compare baseline and border review on held-out JPG/PNG files.

Run: python -m scripts.evaluate_screening PATH
Expected folders: PATH/adult/{NORMAL,PNEUMONIA} and PATH/child/{NORMAL,PNEUMONIA}.
Use de-identified, patient-disjoint data. No images are uploaded.
"""
import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from api.image_utils import decode_image, preprocess
from api.model_service import analyze, classify
from api.predictions import load_model, state


def summary(counts):
    total = sum(counts.values())
    answered = sum(n for (_, pred), n in counts.items() if pred in ("NORMAL", "PNEUMONIA"))
    correct = sum(n for (truth, pred), n in counts.items() if truth == pred)
    return {
        "images": total,
        "answered": answered,
        "coverage": round(answered / total, 4) if total else None,
        "accuracy_on_answered": round(correct / answered, 4) if answered else None,
        "pneumonia_called_normal": counts["PNEUMONIA", "NORMAL"],
        "normal_called_pneumonia": counts["NORMAL", "PNEUMONIA"],
        "review_or_unsupported": total - answered,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    files = [(group, label, path)
             for group in ("adult", "child")
             for label in ("NORMAL", "PNEUMONIA")
             for path in sorted((args.directory / group / label).glob("*"))
             if path.suffix.lower() in (".jpg", ".jpeg", ".png") and path.is_file()]
    if not files:
        parser.error("No images found in the expected folders.")
    load_model()
    counts = {}
    for group, truth, path in files:
        raw = path.read_bytes()
        result = analyze(raw, state)["prediction"]
        baseline = result
        if result != "UNSUPPORTED IMAGE":
            gray = cv2.cvtColor(decode_image(raw), cv2.COLOR_BGR2GRAY)
            image = preprocess(gray, state["cfg"]["IMG"])
            tf = state["tf"]
            x = tf.keras.applications.densenet.preprocess_input(image[None].astype(np.float32))
            batch = np.repeat(x, 2, axis=0)
            score = float(state["model"]([batch], training=False).numpy()[0, 0])
            baseline = classify(score, state["cfg"])
        for method, prediction in (("baseline", baseline), ("border_review", result)):
            counts.setdefault((group, method), Counter())[truth, prediction] += 1
    for key, counter in sorted(counts.items()):
        print(key, summary(counter))


if __name__ == "__main__":
    main()
