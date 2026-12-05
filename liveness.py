# ---------------------------------------
# Liveness: is this a real face, or a photo / screen held up to the camera?
# ---------------------------------------
# Two small MiniFASNet models from Minivision's Silent-Face-Anti-Spoofing
# (Apache-2.0), converted to ONNX and run with OpenCV (no new packages).
# Each looks at the face with a different amount of background around it
# (2.7x and 4x the face box), and their scores are averaged.
# Output classes: 0 printed photo, 1 real, 2 screen / replay.
# ---------------------------------------
import os

import cv2
import numpy as np

from core.models import path

MODELS = (("antispoof_v2_s2.7.onnx", 2.7), ("antispoof_v1se_s4.0.onnx", 4.0))
SIZE = 80
_nets = None


def available():
    return all(os.path.exists(path("models", name)) for name, _ in MODELS)


def _load():
    global _nets
    if _nets is None:
        _nets = [(cv2.dnn.readNetFromONNX(path("models", name)), scale) for name, scale in MODELS]
    return _nets


def _crop(image, box, scale):
    """Same crop as the original project: the face box grown by `scale`, kept inside the image."""
    h, w = image.shape[:2]
    x, y, bw, bh = [float(v) for v in box]
    scale = min((h - 1) / bh, (w - 1) / bw, scale)
    nw, nh = bw * scale, bh * scale
    cx, cy = x + bw / 2, y + bh / 2
    x1, y1, x2, y2 = cx - nw / 2, cy - nh / 2, cx + nw / 2, cy + nh / 2
    if x1 < 0:
        x2 -= x1; x1 = 0
    if y1 < 0:
        y2 -= y1; y1 = 0
    if x2 > w - 1:
        x1 -= x2 - w + 1; x2 = w - 1
    if y2 > h - 1:
        y1 -= y2 - h + 1; y2 = h - 1
    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
    return cv2.resize(image[y1:y2 + 1, x1:x2 + 1], (SIZE, SIZE))


def real_score(image, box):
    """0..1: how sure the models are that this is a live face. box = (x, y, w, h) of the face."""
    if not available() or box[2] < 8 or box[3] < 8:
        return None
    total = np.zeros(3, dtype=np.float32)
    for net, scale in _load():
        patch = _crop(image, box, scale)
        blob = patch.transpose(2, 0, 1)[None].astype(np.float32)      # BGR, 0-255, like the original
        net.setInput(blob)
        total += net.forward().reshape(-1)[:3]
    return float(total[1] / len(MODELS))
