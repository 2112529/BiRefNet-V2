"""Independent alpha prediction with an optional native RGB detail path."""
import torch
from torch import nn
from torch.nn import functional as F


class DetailRefiner(nn.Module):
    def __init__(self, shallow_channels, width=8):
        super().__init__()
        self.rgb = nn.Sequential(
            nn.Conv2d(3, width, 3, padding=1), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1, groups=width), nn.SiLU(),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(shallow_channels + width, width, 1), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
        )
        self.residual = nn.Sequential(
            nn.Conv2d(width + 1, width, 3, padding=1), nn.SiLU(),
            nn.Conv2d(width, 1, 1),
        )
        # Enabling refinement initially preserves the coarse prediction.
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, rgb, shallow, coarse):
        detail = self.rgb(rgb)
        pooled = F.adaptive_avg_pool2d(detail, shallow.shape[-2:])
        context = self.fuse(torch.cat((shallow, pooled), dim=1))
        size = rgb.shape[-2:]
        context = F.interpolate(context, size, mode='bilinear', align_corners=False)
        base = F.interpolate(coarse, size, mode='bilinear', align_corners=False)
        delta = self.residual(torch.cat((context + detail, base.sigmoid()), dim=1))
        return base + delta
