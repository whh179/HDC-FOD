"""Disclosed FDAT-inspired migration, not an exact FDI-Net implementation.

Source: doi:10.1016/j.eswa.2025.128719, Fig. 4 and Eqs. 1--3.
The source leaves spectral parameterization/pooling details ambiguous. Here:
projected C5, 256 channels, GN (small batch), a trainable real 8x8 spectral
grid per channel, bilinear resizing, three serial 5x5 stride-1 max pools.
The real grid is symmetrized so the full FFT preserves conjugate symmetry.
Weights are trained parameters, NOT input-conditioned observability scores.
No image reconstruction loss, additional frames, or inference boxes.
"""

import torch
from torch import nn
from torch.nn import functional as F


class DeepSpectralPooling(nn.Module):
    def __init__(self, channels=256, hidden=64, spectral=True):
        super().__init__()
        self.spectral = spectral
        if spectral:
            self.spectral_logits = nn.Parameter(torch.zeros(1, channels, 8, 8))
        self.norm = nn.GroupNorm(8, channels)
        self.reduce = nn.Sequential(nn.Conv2d(channels, hidden, 1), nn.SiLU())
        self.pool = nn.MaxPool2d(5, stride=1, padding=2)
        self.project = nn.Conv2d(channels + 4 * hidden, channels, 1)
        # Preserve the trained parent on insertion, including pool-only control.
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    def spectral_transform(self, x):
        if not self.spectral:
            return x
        with torch.autocast(device_type=x.device.type, enabled=False):
            height, width = x.shape[-2:]
            logits = F.interpolate(self.spectral_logits.float(), (height, width),
                                   mode="bilinear", align_corners=False)
            iy = (-torch.arange(height, device=x.device)) % height
            ix = (-torch.arange(width, device=x.device)) % width
            logits = .5 * (logits + logits.index_select(-2, iy).index_select(-1, ix))
            gain = 1. + .5 * logits.tanh()
            spectrum = torch.fft.fft2(x.float(), norm="ortho")
            result = torch.fft.ifft2(spectrum * gain, norm="ortho").real
        return result.to(x.dtype)

    def forward(self, x):
        tuned = self.spectral_transform(self.norm(x))
        h0 = self.reduce(tuned)
        h1 = self.pool(h0)
        h2 = self.pool(h1)
        h3 = self.pool(h2)
        return x + self.project(torch.cat([x, h0, h1, h2, h3], 1))
