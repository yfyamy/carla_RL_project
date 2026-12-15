"""Compact three-frame CNN regressor for five camera-only lane measurements."""

import torch
from torch import nn


class LaneGeometryCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(9, 16, kernel_size=5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 6)),
            nn.Flatten(),
            nn.Linear(64 * 4 * 6, 128),
            nn.ReLU(inplace=True),
        )
        self.regressor = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 5),
        )

    def forward(self, rgb_stack):
        if rgb_stack.ndim != 4 or tuple(rgb_stack.shape[1:]) != (9, 96, 160):
            raise ValueError("expected RGB tensor with shape [batch, 9, 96, 160]")
        return self.regressor(self.encoder(rgb_stack))


ARCHITECTURE = {
    "input": "three 160x96 RGB frames, oldest to newest, concatenated on channels, scaled to [0,1]",
    "encoder": [
        "Conv2d(9,16,kernel_size=5,stride=2,padding=2)+ReLU",
        "Conv2d(16,32,kernel_size=3,stride=2,padding=1)+ReLU",
        "Conv2d(32,64,kernel_size=3,stride=2,padding=1)+ReLU",
        "AdaptiveAvgPool2d((4,6))",
        "Flatten",
        "Linear(1536,128)+ReLU",
    ],
    "regression_head": ["Linear(128,64)+ReLU", "Linear(64,5)"],
    "output_order": [
        "lateral_offset_m",
        "heading_error_rad",
        "lane_lateral_5m_m",
        "lane_lateral_10m_m",
        "lane_lateral_15m_m",
    ],
}
