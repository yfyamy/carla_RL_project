"""One-shot checkpoint interpretation in a process separate from training."""

import argparse
import base64
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from PIL import Image, ImageDraw


def overlay(base, heat, alpha=.58):
    heat = np.asarray(heat, dtype=np.float32)
    scale = float(np.percentile(heat, 99.5)) if heat.size else 0.
    heat = np.clip(heat / max(scale, 1e-12), 0., 1.)
    # A compact blue-to-red heat map with a yellow high-response region.
    color = np.stack((np.clip(1.8 * heat, 0, 1),
                      np.clip(1.8 - np.abs(heat - .55) * 3.2, 0, 1),
                      np.clip(1.2 - 1.8 * heat, 0, 1)), axis=-1)
    color = (color * 255).astype(np.uint8)
    mask = heat[..., None] * alpha
    mixed = np.asarray(base, dtype=np.float32) * (1 - mask) + color * mask
    return Image.fromarray(np.clip(mixed, 0, 255).astype(np.uint8))


def maps_png(rgb, activation, steering, acceleration):
    base = Image.fromarray(np.transpose(rgb, (1, 2, 0)), mode="RGB")
    size = base.size
    activation = np.maximum(activation, 0.)
    panels = [overlay(base, Image.fromarray(activation).resize(size, Image.Resampling.BILINEAR)),
              overlay(base, Image.fromarray(steering).resize(size, Image.Resampling.BILINEAR)),
              overlay(base, Image.fromarray(acceleration).resize(size, Image.Resampling.BILINEAR))]
    labels = ("CNN activation", "Steering saliency", "Acceleration saliency")
    panel_w, panel_h = size
    canvas = Image.new("RGB", (panel_w * len(panels), panel_h + 24), "#17191b")
    draw = ImageDraw.Draw(canvas)
    for i, (panel, title) in enumerate(zip(panels, labels)):
        x = i * panel_w
        draw.text((x + 3, 4), title, fill="#eeeeea")
        canvas.paste(panel, (x, 24))
    buffer = BytesIO()
    canvas.save(buffer, format="PNG", optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def inspect(checkpoint: Path, snapshot: Path):
    with np.load(snapshot, allow_pickle=False) as data:
        rgb = np.asarray(data["rgb"], dtype=np.uint8)
        navigation = np.asarray(data["navigation"], dtype=np.float32)
    if rgb.ndim == 4:
        rgb = rgb[0]
    if rgb.shape[0] not in (1, 3, 4) and rgb.shape[-1] in (1, 3, 4):
        rgb = np.transpose(rgb, (2, 0, 1))
    rgb = rgb[:3]
    if navigation.ndim > 1:
        navigation = navigation[0]
    model = PPO.load(str(checkpoint), device="cpu")
    policy = model.policy
    activations = {}
    hooks = []
    vision = getattr(policy.features_extractor, "vision", None)
    if vision is not None:
        for name, layer in vision.named_modules():
            if isinstance(layer, torch.nn.Conv2d):
                def capture(_module, _inputs, output, key=name):
                    activations[key] = output.detach()
                hooks.append(layer.register_forward_hook(capture))
    obs = {
        "rgb": torch.from_numpy(rgb[None].copy()).float().div_(255).requires_grad_(True),
        "navigation": torch.from_numpy(navigation[None].copy()).float(),
    }
    try:
        features = policy.features_extractor(obs)
        latent_pi, latent_vf = policy.mlp_extractor(features)
        action_mean = policy.action_net(latent_pi)
        value = policy.value_net(latent_vf)
        steer_grad = torch.autograd.grad(action_mean[0, 0], obs["rgb"], retain_graph=True)[0]
        accel_grad = torch.autograd.grad(action_mean[0, 1], obs["rgb"], retain_graph=True)[0]
        value_grad = torch.autograd.grad(value[0, 0], obs["rgb"])[0]
        representative = next(iter(activations.values()), None)
        if representative is None:
            raise ValueError("Checkpoint has no convolutional vision activation to visualize")
        activation_map = representative[0].relu().mean(dim=0).cpu().numpy()
        saliency = steer_grad.abs().mean(dim=1)[0]
        acceleration_saliency = accel_grad.abs().mean(dim=1)[0]
        value_saliency = value_grad.abs().mean(dim=1)[0]
        steer_map = saliency.detach().cpu().numpy()
        accel_map = acceleration_saliency.detach().cpu().numpy()
        result = {
            "event": "inspection",
            "checkpoint": str(checkpoint),
            "action_mean": [float(x) for x in action_mean.detach().cpu().flatten()],
            "value": float(value.detach().cpu().item()),
            "activations": {name: {"shape": list(value.shape[1:]),
                                    "mean_abs": float(value.abs().mean()),
                                    "max_abs": float(value.abs().max())}
                            for name, value in activations.items()},
            "steering_saliency": {"mean": float(saliency.mean()), "max": float(saliency.max()),
                                  "top_pixel": [int(x) for x in np.unravel_index(
                                      int(saliency.argmax()), tuple(saliency.shape))]},
            "value_saliency": {"mean": float(value_saliency.mean()), "max": float(value_saliency.max()),
                               "top_pixel": [int(x) for x in np.unravel_index(
                                   int(value_saliency.argmax()), tuple(value_saliency.shape))]},
            "acceleration_saliency": {"mean": float(acceleration_saliency.mean()),
                                      "max": float(acceleration_saliency.max()),
                                      "top_pixel": [int(x) for x in np.unravel_index(
                                          int(acceleration_saliency.argmax()),
                                          tuple(acceleration_saliency.shape))]},
            "maps_png": maps_png(rgb, activation_map, steer_map, accel_map),
        }
        print(json.dumps(result, allow_nan=False), flush=True)
    finally:
        for hook in hooks:
            hook.remove()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    args = parser.parse_args()
    inspect(args.checkpoint, args.snapshot)


if __name__ == "__main__":
    main()
