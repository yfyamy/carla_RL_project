# DIO-54 · Driving Image Observations

DIO-54 contains two YOLOX-S models from Run 54. R3 detects road objects in the front image. The traffic-light crop detector takes a closer look at an image region selected by the caller.

| Model | ONNX for inference | PyTorch weights |
| --- | --- | --- |
| R3 road-object detector | `models/r3-1280x768.onnx` | `models/r3.pt` |
| Traffic-light crop detector | `models/traffic-light-crop.onnx` | `models/traffic-light-crop.pt` |

The models return boxes and class scores. Route-to-signal association, lamp-color reading, stereo, and driving control are downstream steps handled by the integrating team.

## Try an image

```sh
python -m pip install -r requirements.txt
python detect.py r3 front.jpg --confidence 0.25
python detect.py crop traffic-light-crop.jpg --confidence 0.50
```

The example uses ONNX Runtime's CPU provider and returns JSON boxes. Supply an original 1280 × 768 front image for R3. For the crop example, supply the cropped image itself. The output coordinates are relative to that image. [ONNX Runtime Python API](https://onnxruntime.ai/docs/api/python/api_summary.html)

## Model inputs and outputs

| Field | R3 | Crop detector |
| --- | --- | --- |
| Tensor name | `images` | `images` |
| Input dimensions | `[1, 3, 768, 1280]` | `[1, 3, H, W]`, with H and W padded to multiples of 32 |
| Pixels | BGR, float32, 0–255 | BGR, float32, 0–255 |
| Geometry | Native image size | Keep crop pixels at native scale. Pad only the bottom and right with 114. |
| Tensor name | `predictions` | `predictions` |
| Output dimensions | `[1, 20160, 12]` | `[1, number_of_proposals, 6]` |
| Class-score order | Pedestrian, bicycle, car, motorcycle, bus, truck, traffic light | Traffic light |

Each prediction row contains `cx, cy, width, height, objectness, class_probabilities...`. Box centers and sizes are already decoded into input pixel units. Confidence is objectness times the largest class probability. Convert center-size boxes to corner coordinates, apply class-aware NMS at IoU 0.50, and clip to the unpadded image. To place a crop detection in the front image, add the crop origin to its coordinates.

For MetaDrive, match the front camera orientation and field of view used for validation, then confirm channel order and value range with a saved frame. The CARLA front camera was mounted 0.8 m forward of the actor origin, 1.45 m above it, pitched down 4°, with a 90° horizontal field of view. The supplied ONNX graphs use opset 12. MetaDrive closed-loop behavior is still to be evaluated.

The original PyTorch checkpoints hold their model parameters under the `model` key. Construct a YOLOX-S network with depth 0.33, width 0.50, SiLU, and the class counts above. Use batch-normalization epsilon 0.001 to match the training setup. R3 uses COCO class IDs `0, 1, 2, 3, 5, 7, 9`. The crop model uses class ID `9`. [YOLOX upstream project](https://github.com/Megvii-BaseDetection/YOLOX)

The `SHA256SUMS` file records the bundle payload hashes.
