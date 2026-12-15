"""Shared visual, perception, and SB3 feature networks for Model D.

RGB inputs are three RGB frames concatenated on the channel axis in
oldest-to-newest order. Values passed to :class:`VisualEncoder` are floats in
[0, 1]. The SB3 observation space intentionally contains only RGB, speed, and
the follow/left/right route command; pose and geometry targets are labels.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


WIDTH, HEIGHT = 320, 192
RGB_CHANNELS = 9
COMMANDS = ("follow", "left", "right")
SPEED_SCALE = 12.0
NAV_DIM = 1 + len(COMMANDS)
GEOMETRY_DIM = 13


def observation_space() -> gym.spaces.Dict:
    """SB3 inputs: stacked uint8 RGB and normalized speed + route command."""
    return gym.spaces.Dict({
        "rgb": gym.spaces.Box(0, 255, (RGB_CHANNELS, HEIGHT, WIDTH), dtype=np.uint8),
        "navigation": gym.spaces.Box(-1.0, 1.0, (NAV_DIM,), dtype=np.float32),
    })


def navigation(speed: float, command: str) -> np.ndarray:
    """Pack speed and one of follow/left/right; targets never enter here."""
    if command not in COMMANDS:
        raise ValueError(f"command must be one of {COMMANDS}, got {command!r}")
    values = np.zeros(NAV_DIM, dtype=np.float32)
    values[0] = np.clip(float(speed) / SPEED_SCALE, -1.0, 1.0)
    values[1 + COMMANDS.index(command)] = 1.0
    return values


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.norm1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.norm2 = nn.BatchNorm2d(out_channels)
        self.shortcut = (nn.Identity() if stride == 1 and in_channels == out_channels else
                         nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                                       nn.BatchNorm2d(out_channels)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.norm1(self.conv1(x)), inplace=True)
        y = self.norm2(self.conv2(y))
        return F.relu(y + self.shortcut(x), inplace=True)


class BottleneckBlock(nn.Module):
    """Parameter-efficient 512-channel residual block (ResNet bottleneck)."""
    expansion = 4

    def __init__(self, in_channels: int, bottleneck_channels: int, stride: int = 1):
        super().__init__()
        out_channels = bottleneck_channels * self.expansion
        self.conv1 = nn.Conv2d(in_channels, bottleneck_channels, 1, bias=False)
        self.norm1 = nn.BatchNorm2d(bottleneck_channels)
        self.conv2 = nn.Conv2d(bottleneck_channels, bottleneck_channels, 3, stride, 1, bias=False)
        self.norm2 = nn.BatchNorm2d(bottleneck_channels)
        self.conv3 = nn.Conv2d(bottleneck_channels, out_channels, 1, bias=False)
        self.norm3 = nn.BatchNorm2d(out_channels)
        self.shortcut = (nn.Identity() if stride == 1 and in_channels == out_channels else
                         nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                                       nn.BatchNorm2d(out_channels)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.norm1(self.conv1(x)), inplace=True)
        y = F.relu(self.norm2(self.conv2(y)), inplace=True)
        y = self.norm3(self.conv3(y))
        return F.relu(y + self.shortcut(x), inplace=True)


class VisualEncoder(nn.Module):
    """Residual visual encoder with spatial pooling and auxiliary predictions.

    ``forward`` returns a 512-D latent. ``perception`` returns a 13-value
    unconstrained geometry regression and three full-resolution binary-map
    logits (use BCEWithLogitsLoss for those logits).
    """

    def __init__(self, in_channels: int = RGB_CHANNELS, feature_dim: int = 512,
                 geometry_dim: int = GEOMETRY_DIM):
        super().__init__()
        if in_channels != RGB_CHANNELS:
            raise ValueError(f"Model D expects {RGB_CHANNELS} stacked RGB channels")
        self.feature_dim = int(feature_dim)
        self.geometry_dim = int(geometry_dim)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),
        )
        self.stage1 = self._stage(32, 64, blocks=2, stride=1)
        self.stage2 = self._stage(64, 128, blocks=2, stride=2)
        self.stage3 = self._stage(128, 256, blocks=2, stride=2)
        self.stage4 = nn.Sequential(BottleneckBlock(256, 128, stride=2),
                                    BottleneckBlock(512, 128, stride=1))

        # A 2x2 spatial grid keeps coarse vertical and lateral layout in the
        # policy representation rather than collapsing the image to a mean.
        self.spatial_pool = nn.AdaptiveAvgPool2d((2, 2))
        self.projection = nn.Sequential(nn.Flatten(), nn.Linear(512 * 4, feature_dim),
                                        nn.LayerNorm(feature_dim), nn.ReLU(inplace=True))
        self.geometry_head = nn.Sequential(nn.Linear(feature_dim, 256), nn.ReLU(inplace=True),
                                           nn.Linear(256, geometry_dim))
        self.seg_top = nn.Conv2d(512, 128, 1, bias=False)
        self.seg_skip3 = nn.Conv2d(256, 128, 1, bias=False)
        self.seg_refine3 = self._refine(128, 128)
        self.seg_up2 = nn.Conv2d(128, 64, 1, bias=False)
        self.seg_skip2 = nn.Conv2d(128, 64, 1, bias=False)
        self.seg_refine2 = self._refine(64, 64)
        self.seg_up1 = nn.Conv2d(64, 32, 1, bias=False)
        self.seg_skip1 = nn.Conv2d(64, 32, 1, bias=False)
        self.seg_refine1 = self._refine(32, 32)
        self.segmentation_logits = nn.Conv2d(32, 3, 1)
        self._initialize()

    @staticmethod
    def _stage(in_channels: int, out_channels: int, blocks: int, stride: int) -> nn.Sequential:
        layers = [BasicBlock(in_channels, out_channels, stride)]
        layers.extend(BasicBlock(out_channels, out_channels) for _ in range(blocks - 1))
        return nn.Sequential(*layers)

    def _initialize(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, (nn.BatchNorm2d, nn.LayerNorm)):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    @staticmethod
    def _as_nchw(rgb: torch.Tensor) -> torch.Tensor:
        # Also accept [B,T,C,H,W] for sequence-oriented data loaders.
        if rgb.ndim == 5:
            if rgb.shape[1:3] == (3, 3):
                rgb = rgb.reshape(rgb.shape[0], 9, rgb.shape[-2], rgb.shape[-1])
            elif rgb.shape[1:3] == (3, 1):
                raise ValueError("Expected three RGB frames, received single-channel frames")
            else:
                raise ValueError("5-D RGB must have shape [B,3,3,H,W]")
        if rgb.ndim != 4 or rgb.shape[1] != RGB_CHANNELS:
            raise ValueError(f"RGB must have shape [B,9,H,W], got {tuple(rgb.shape)}")
        if rgb.shape[-2:] != (HEIGHT, WIDTH):
            raise ValueError(f"RGB must be {HEIGHT}x{WIDTH}, got {tuple(rgb.shape[-2:])}")
        return rgb

    def _backbone(self, rgb: torch.Tensor) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        x = self._as_nchw(rgb)
        if not torch.is_floating_point(x):
            raise TypeError("VisualEncoder expects normalized floating point RGB in [0,1]")
        x = self.stem(x)
        stage1 = self.stage1(x)       # stride 4: thin lane and road edges
        stage2 = self.stage2(stage1)  # stride 8
        stage3 = self.stage3(stage2)  # stride 16
        stage4 = self.stage4(stage3)  # stride 32, 512 channels
        latent = self.projection(self.spatial_pool(stage4))
        return (stage1, stage2, stage3, stage4), latent

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        """Return the shared latent for normalized ``[B,9,192,320]`` RGB."""
        _, latent = self._backbone(rgb)
        return latent

    def perception(self, rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return geometry ``[B,13]`` and segmentation logits ``[B,3,H,W]``."""
        skips, latent = self._backbone(rgb)
        geometry = self.geometry_head(latent)
        stage1, stage2, stage3, stage4 = skips
        x = self.seg_top(stage4)
        x = F.interpolate(x, size=stage3.shape[-2:], mode="bilinear", align_corners=False)
        x = self.seg_refine3(x + self.seg_skip3(stage3))
        x = F.interpolate(x, size=stage2.shape[-2:], mode="bilinear", align_corners=False)
        x = self.seg_refine2(self.seg_up2(x) + self.seg_skip2(stage2))
        x = F.interpolate(x, size=stage1.shape[-2:], mode="bilinear", align_corners=False)
        x = self.seg_refine1(self.seg_up1(x) + self.seg_skip1(stage1))
        x = F.interpolate(x, size=(HEIGHT, WIDTH), mode="bilinear", align_corners=False)
        segmentation = self.segmentation_logits(x)
        return geometry, segmentation

    @staticmethod
    def _refine(channels: int, out_channels: int) -> nn.Sequential:
        return nn.Sequential(nn.Conv2d(channels, out_channels, 3, padding=1, bias=False),
                             nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True))


class DrivingFeatures(BaseFeaturesExtractor):
    """SB3 extractor sharing a residual visual encoder plus navigation input."""

    def __init__(self, space: gym.spaces.Dict, feature_dim: int = 512,
                 navigation_dim: int = 32):
        if not isinstance(space, gym.spaces.Dict) or set(space.spaces) != {"rgb", "navigation"}:
            raise ValueError("DrivingFeatures requires rgb and navigation observations only")
        if tuple(space.spaces["rgb"].shape) != (RGB_CHANNELS, HEIGHT, WIDTH):
            raise ValueError(f"rgb observation must be {(RGB_CHANNELS, HEIGHT, WIDTH)}")
        if tuple(space.spaces["navigation"].shape) != (NAV_DIM,):
            raise ValueError(f"navigation observation must have shape {(NAV_DIM,)}")
        super().__init__(space, features_dim=feature_dim + navigation_dim)
        self.vision = VisualEncoder(feature_dim=feature_dim)
        self.navigation = nn.Sequential(nn.Linear(NAV_DIM, navigation_dim), nn.ReLU(inplace=True))

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        rgb = observations["rgb"]
        # SB3 normalize_images=True passes normalized floats. Direct callers
        # may also pass uint8 source images.
        rgb = rgb.float().div(255.0) if not torch.is_floating_point(rgb) else rgb.float()
        vision = self.vision(rgb)
        navigation_features = self.navigation(observations["navigation"].float())
        return torch.cat((vision, navigation_features), dim=1)


def trainable_parameter_count(module: nn.Module) -> int:
    """Return the exact number of trainable parameters in a module or policy."""
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)

