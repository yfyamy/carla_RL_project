"""Training-only route-conditioned signal supervision on the Urban feature space."""

import torch
from torch import nn
from torch.nn import functional as F


class SignalAuxiliary(nn.Module):
    """Predict the route-relevant light and stop line from learned features.

    A command-conditioned positive target identifies the relevant head. Other
    heads in the image remain distractors and are never passed as inputs.
    """

    def __init__(self, features=544):
        super().__init__()
        self.projection = nn.Sequential(nn.Linear(features, 128), nn.ReLU())
        self.presence = nn.Linear(128, 1)
        self.state = nn.Linear(128, 3)
        self.head_box = nn.Linear(128, 4)
        self.stop_line = nn.Linear(128, 4)
        self.stop_distance = nn.Linear(128, 1)

    def forward(self, features):
        hidden = self.projection(features)
        return {"presence": self.presence(hidden).squeeze(-1), "state": self.state(hidden),
                "head_box": self.head_box(hidden).sigmoid(), "stop_line": self.stop_line(hidden).sigmoid(),
                "stop_distance_m": self.stop_distance(hidden).squeeze(-1)}


def signal_supervision(prediction, target):
    """Mask invisible locations and unknown states while retaining negatives."""
    logits = prediction["presence"]
    loss = {"presence": F.binary_cross_entropy_with_logits(logits, target["presence"].float())}
    for field, flag in (("head_box", "head_visible"), ("stop_line", "line_visible"),
                        ("stop_distance_m", "distance_valid"), ("state", "state_valid")):
        valid = target[flag].bool()
        values = prediction[field][valid]
        truth = target[field][valid]
        if not valid.any():
            loss[field] = values.sum()
        elif field == "state":
            loss[field] = F.cross_entropy(values, truth.long())
        else:
            scale = 20. if field == "stop_distance_m" else 1.
            loss[field] = F.smooth_l1_loss(values / scale, truth / scale)
    return loss
