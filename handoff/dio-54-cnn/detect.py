"""Run one DIO-54 ONNX detector on a front image or a traffic-light crop."""

import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
CLASSES = {
    "r3": ("pedestrian", "bicycle", "car", "motorcycle", "bus", "truck", "traffic light"),
    "crop": ("traffic light",),
}
FILES = {"r3": "r3-1280x768.onnx", "crop": "traffic-light-crop.onnx"}


def prepare_image(image, model):
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or not image.size:
        raise ValueError("Expected a nonempty uint8 BGR image with shape H × W × 3")
    height, width = image.shape[:2]
    if model == "r3":
        if (height, width) != (768, 1280):
            raise ValueError("R3 expects a native 1280 × 768 image")
    elif model == "crop":
        padded = np.full((((height + 31) // 32) * 32, ((width + 31) // 32) * 32, 3), 114, dtype=np.uint8)
        padded[:height, :width] = image
        image = padded
    else:
        raise ValueError(f"Unknown model {model}")
    return np.ascontiguousarray(image.transpose(2, 0, 1)[None], dtype=np.float32)


def decode(predictions, image_shape, model, confidence):
    if not np.isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError("Confidence must be in [0, 1]")
    names = CLASSES[model]
    if predictions.ndim != 3 or predictions.shape[0] != 1 or predictions.shape[2] != 5 + len(names):
        raise ValueError("Unexpected model output shape")
    rows = predictions[0]
    classes = np.argmax(rows[:, 5:], axis=1)
    scores = rows[:, 4] * rows[np.arange(len(rows)), 5 + classes]
    keep = (scores > confidence) & np.isfinite(rows).all(axis=1)
    rows, classes, scores = rows[keep], classes[keep], scores[keep]
    centers, half = rows[:, :2], rows[:, 2:4] / 2
    boxes = np.concatenate((centers - half, centers + half), axis=1)
    areas = np.prod(np.maximum(boxes[:, 2:] - boxes[:, :2], 0), axis=1)
    pending = np.argsort(-scores, kind="stable")
    detections = []
    height, width = image_shape[:2]
    while pending.size:
        best, rest = pending[0], pending[1:]
        a, b, c, d = np.clip(boxes[best], 0, [width, height, width, height])
        if a < c and b < d:
            detections.append({"class": names[classes[best]], "score": float(scores[best]),
                               "box_xyxy": [float(a), float(b), float(c), float(d)]})
        a = np.maximum(boxes[best, :2], boxes[rest, :2])
        b = np.minimum(boxes[best, 2:], boxes[rest, 2:])
        intersection = np.prod(np.maximum(b - a, 0), axis=1)
        union = areas[best] + areas[rest] - intersection
        iou = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
        pending = rest[(classes[rest] != classes[best]) | (iou <= 0.50)]
    return detections


def main():
    from PIL import Image
    import onnxruntime as ort

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=FILES)
    parser.add_argument("image", type=Path)
    parser.add_argument("--confidence", type=float, default=0.25)
    args = parser.parse_args()
    with Image.open(args.image) as source:
        bgr = np.asarray(source.convert("RGB"))[:, :, ::-1]
    tensor = prepare_image(bgr, args.model)
    session = ort.InferenceSession(str(ROOT / "models" / FILES[args.model]), providers=["CPUExecutionProvider"])
    output, = session.run(["predictions"], {"images": tensor})
    print(json.dumps(decode(output, bgr.shape, args.model, args.confidence), indent=2))


if __name__ == "__main__":
    main()
