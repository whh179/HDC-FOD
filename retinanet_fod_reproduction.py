"""PyTorch reimplementation of Chen et al. (2026), not an exact official-code run.

Reference: doi:10.1007/s11227-026-08833-7, Fig. 2 and Sections 3.1--3.4.
ResNet50/FPN and RetinaNet heads are torchvision COCO-V1 components. A residual
BiFormer-style block refines projected C5; one shared CARAFE replaces both FPN
upsampling operations. These choices resolve underspecified/broken upstream code
and are disclosed in the experiment report. The optional paper_frequency variant
adds our experimental frequency residual; it is NOT the original FDI-Net FDAT.
"""

from collections import OrderedDict
import math

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50
from torchvision.models.detection.backbone_utils import _resnet_fpn_extractor
from torchvision.models.detection.retinanet import RetinaNet
from torchvision.ops.feature_pyramid_network import LastLevelP6P7
from torchvision.ops.misc import FrozenBatchNorm2d
from fdat_fod_adapter import DeepSpectralPooling


class BiLevelRoutingAttention(nn.Module):
    """Region top-k routing followed by multi-head attention in selected regions."""

    def __init__(self, channels=256, num_heads=8, n_win=7, topk=4):
        super().__init__()
        if channels % num_heads:
            raise ValueError("channels must be divisible by num_heads")
        self.channels, self.heads = channels, num_heads
        self.n_win, self.topk = n_win, topk
        self.qkv = nn.Linear(channels, channels * 3)
        self.lepe = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.output = nn.Linear(channels, channels)

    def forward(self, x):
        b, c, h, w = x.shape
        n = self.n_win
        ph, pw = (-h) % n, (-w) % n
        padded = F.pad(x, (0, pw, 0, ph))
        hp, wp = padded.shape[-2:]
        wh, ww = hp // n, wp // n
        tokens = padded.permute(0, 2, 3, 1).reshape(b, n, wh, n, ww, c)
        tokens = tokens.permute(0, 1, 3, 2, 4, 5).reshape(b, n * n, wh * ww, c)
        q, k, v = self.qkv(tokens).chunk(3, dim=-1)
        # Routing is discrete, as in the publisher-linked TopkRouting implementation.
        route_logits = (q.mean(2).detach() * c ** -0.5) @ k.mean(2).detach().transpose(-1, -2)
        route = route_logits.topk(min(self.topk, n * n), dim=-1).indices
        batch_index = torch.arange(b, device=x.device)[:, None, None]
        selected_k = k[batch_index, route].flatten(2, 3)
        selected_v = v[batch_index, route].flatten(2, 3)
        head_dim = c // self.heads

        def heads(tensor):
            return tensor.reshape(b, n * n, -1, self.heads, head_dim).permute(0, 1, 3, 2, 4)

        qh, kh, vh = heads(q), heads(selected_k), heads(selected_v)
        # The source uses total qk dimension rather than per-head dimension for scale.
        attention = ((qh @ kh.transpose(-1, -2)) * c ** -0.5).softmax(dim=-1)
        output = (attention @ vh).permute(0, 1, 3, 2, 4).reshape(b, n * n, wh * ww, c)
        value_map = v.reshape(b, n, n, wh, ww, c).permute(0, 1, 3, 2, 4, 5)
        value_map = value_map.reshape(b, hp, wp, c).permute(0, 3, 1, 2)
        output = output.reshape(b, n, n, wh, ww, c).permute(0, 1, 3, 2, 4, 5)
        output = output.reshape(b, hp, wp, c)
        output = self.output(output + self.lepe(value_map).permute(0, 2, 3, 1))
        return output.permute(0, 3, 1, 2)[:, :, :h, :w].contiguous()


class BiFormerFeatureBlock(nn.Module):
    """Single residual BRA/FFN block; depth is an explicit pilot assumption."""

    def __init__(self, channels=256):
        super().__init__()
        self.norm1 = nn.LayerNorm(channels)
        self.attention = BiLevelRoutingAttention(channels)
        self.norm2 = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(
            nn.Conv2d(channels, channels * 4, 1), nn.GELU(), nn.Conv2d(channels * 4, channels, 1)
        )

    @staticmethod
    def normalize(x, norm):
        return norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()

    def forward(self, x):
        x = x + self.attention(self.normalize(x, self.norm1))
        return x + self.ffn(self.normalize(x, self.norm2))


class CARAFE(nn.Module):
    """Content-aware upsampling, ported from the author's active FPN module."""

    def __init__(self, channels=256, kernel_size=3, scale=2):
        super().__init__()
        self.kernel_size, self.scale = kernel_size, scale
        self.down = nn.Conv2d(channels, channels // 4, 1)
        self.encoder = nn.Conv2d(channels // 4, scale ** 2 * kernel_size ** 2, kernel_size,
                                 padding=kernel_size // 2)
        self.out = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        s, k = self.scale, self.kernel_size
        kernels = F.pixel_shuffle(self.encoder(self.down(x)), s).softmax(dim=1)
        kernels = kernels.unfold(2, s, s).unfold(3, s, s)
        kernels = kernels.reshape(b, k * k, h, w, s * s).permute(0, 2, 3, 1, 4)
        patches = F.unfold(x, kernel_size=k, padding=k // 2)
        patches = patches.reshape(b, c, k * k, h, w).permute(0, 3, 4, 1, 2)
        output = torch.matmul(patches, kernels).reshape(b, h, w, c * s * s)
        output = F.pixel_shuffle(output.permute(0, 3, 1, 2).contiguous(), s)
        return self.out(output)


class SmallDetailFrequencyResidual(nn.Module):
    """Candidate feature-domain spectral residual, not a transplant of FDAT.

    Three smooth radial bands cover the non-DC spectrum of compressed features.
    Per-channel band-energy descriptors predict relative band weights. A spatial
    gate controls the projected residual; zero output initialization preserves
    the parent detector exactly before training. Neither target boxes nor clean
    images are required at inference. Small-target intent comes from placement
    at stride 8/16, not an assertion that high frequency uniquely identifies FOD.
    """

    def __init__(self, channels=256, hidden=32):
        super().__init__()
        self.compress = nn.Sequential(nn.Conv2d(channels, hidden, 1, bias=False),
                                      nn.GroupNorm(8, hidden), nn.GELU())
        self.band_router = nn.Sequential(nn.Linear(3, 8), nn.GELU(), nn.Linear(8, 3))
        self.project = nn.Conv2d(hidden, channels, 1, bias=False)
        self.spatial_gate = nn.Sequential(nn.Conv2d(2, 8, 3, padding=1), nn.GELU(),
                                           nn.Conv2d(8, 1, 1))
        nn.init.zeros_(self.band_router[-1].weight)
        nn.init.zeros_(self.band_router[-1].bias)
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.spatial_gate[-1].weight)
        nn.init.constant_(self.spatial_gate[-1].bias, -2.)

    @staticmethod
    def band_masks(height, width, device):
        fy = torch.fft.fftfreq(height, device=device)[:, None]
        fx = torch.fft.rfftfreq(width, device=device)[None, :]
        radius = (fy.square() + fx.square()).sqrt() / math.sqrt(.5)
        low = torch.exp(-.5 * (radius / .2).square())
        broad = torch.exp(-.5 * (radius / .6).square())
        masks = torch.stack([low, broad - low, 1 - broad])
        # Exclude the DC component; this branch is not global brightness scaling.
        masks[:, 0, 0] = 0
        return masks

    def forward(self, x):
        compressed = self.compress(x)
        # CUDA half FFT restricts spatial sizes; keep spectral math FP32 under AMP.
        with torch.autocast(device_type=x.device.type, enabled=False):
            z = compressed.float()
            height, width = z.shape[-2:]
            spectrum = torch.fft.rfft2(z, norm="ortho")
            masks = self.band_masks(height, width, x.device)
            energy = torch.einsum("bchw,khw->bck", spectrum.abs(), masks)
            energy = torch.log1p(energy / masks.sum((-2, -1)).clamp_min(1e-6))
        weights = self.band_router(energy).softmax(-1) * 3.
        with torch.autocast(device_type=x.device.type, enabled=False):
            modulation = torch.einsum("bck,khw->bchw", weights.float(), masks)
            filtered = torch.fft.irfft2(spectrum * modulation, s=(height, width), norm="ortho")
        residual = self.project(filtered.to(compressed.dtype))
        context = torch.cat([compressed.mean(1, keepdim=True),
                             compressed.square().mean(1, keepdim=True).clamp_min(1e-6).sqrt()], 1)
        gate = self.spatial_gate(context).sigmoid()
        return x + gate * residual


class DirectFrequencyResidual(nn.Module):
    """Identity-initialized spectral residual with a direct router gradient.

    Apply bounded signed gains directly to the original lateral feature's
    non-DC frequency bands. A zero router output means zero correction, while
    its last layer receives detection gradients on the first backward pass.
    This removes the zero output projection that attenuated the old router.
    Spatial gating and band locations remain learned/fixed respectively; the
    model still operates on one image without a restoration target.
    """

    max_gain = .5

    def __init__(self, channels=256, adaptive_bands=True, use_spatial_gate=True):
        super().__init__()
        self.adaptive_bands = adaptive_bands
        self.use_spatial_gate = use_spatial_gate
        if not adaptive_bands:
            self.register_buffer("fixed_band_energy", torch.zeros(1, channels, 3))
        self.band_router = nn.Sequential(nn.Linear(3, 8), nn.GELU(), nn.Linear(8, 3))
        self.spatial_gate = nn.Sequential(nn.Conv2d(2, 8, 3, padding=1), nn.GELU(),
                                           nn.Conv2d(8, 1, 1))
        nn.init.zeros_(self.band_router[-1].weight)
        nn.init.zeros_(self.band_router[-1].bias)
        nn.init.zeros_(self.spatial_gate[-1].weight)
        nn.init.zeros_(self.spatial_gate[-1].bias)
        if not use_spatial_gate:
            self.spatial_gate.requires_grad_(False)

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            z = x.float()
            height, width = z.shape[-2:]
            spectrum = torch.fft.rfft2(z, norm="ortho")
            masks = SmallDetailFrequencyResidual.band_masks(height, width, x.device)
            energy = torch.einsum("bchw,khw->bck", spectrum.abs(), masks)
            energy = torch.log1p(energy / masks.sum((-2, -1)).clamp_min(1e-6))
            # Normalize only the gate's context, not the spectrum to be adjusted.
            normalizer = z.square().mean((1, 2, 3), keepdim=True).clamp_min(1e-6).sqrt()
            normalized = z / normalizer
            context = torch.cat([normalized.mean(1, keepdim=True),
                                 normalized.square().mean(1, keepdim=True).clamp_min(1e-6).sqrt()], 1)
        router_input = energy if self.adaptive_bands else self.fixed_band_energy.expand(energy.shape[0], -1, -1)
        gains = self.max_gain * self.band_router(router_input).tanh()
        with torch.autocast(device_type=x.device.type, enabled=False):
            modulation = torch.einsum("bck,khw->bchw", gains.float(), masks)
            residual = torch.fft.irfft2(spectrum * modulation, s=(height, width), norm="ortho")
        gate = self.compute_gate(x, context)
        return x + gate * residual.to(x.dtype)


    def compute_gate(self, x, context):
        return self.spatial_gate(context.to(x.dtype)).sigmoid() if self.use_spatial_gate else .5


class RegionGuidedFrequencyResidual(DirectFrequencyResidual):
    """Candidate bridge between spectral correction and small-object fusion.

    Predict a target-region gate from lateral semantic features. Bounding boxes
    provide optional TRAINING supervision in the experiment runner; forward and
    inference never take boxes. This is our proposed adaptation, not FDAT/DGAI.
    """

    def __init__(self, channels=256, hidden=16):
        super().__init__(channels)
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False), nn.GroupNorm(4, hidden), nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden), nn.GELU(),
            nn.Conv2d(hidden, 1, 1))
        nn.init.zeros_(self.spatial_gate[-1].weight)
        nn.init.zeros_(self.spatial_gate[-1].bias)
        self.gate_logits = None

    def compute_gate(self, x, context):
        logits = self.spatial_gate(x)
        self.gate_logits = logits if self.training else None
        return logits.sigmoid()


class PaperFPN(nn.Module):
    def __init__(self, original, frequency=False):
        super().__init__()
        # Keep pretrained state-dict names unchanged for all common FPN weights.
        self.inner_blocks = original.inner_blocks
        self.layer_blocks = original.layer_blocks
        self.extra_blocks = original.extra_blocks
        self.biformer = BiFormerFeatureBlock(256)
        self.carafe = CARAFE(256)
        if frequency == "direct_region":
            self.frequency_refiners = nn.ModuleDict({str(i): RegionGuidedFrequencyResidual(256) for i in [0, 1]})
        elif isinstance(frequency, str) and frequency.startswith("direct"):
            self.frequency_refiners = nn.ModuleDict({str(i): DirectFrequencyResidual(
                256, adaptive_bands=frequency != "direct_static",
                use_spatial_gate=frequency != "direct_constant_gate") for i in [0, 1]})
        else:
            self.frequency_refiners = nn.ModuleDict(
                {str(i): SmallDetailFrequencyResidual(256) for i in [0, 1]} if frequency else {})

    def forward(self, features):
        names = list(features.keys())
        source = list(features.values())
        current = self.inner_blocks[-1](source[-1])
        if hasattr(self, "deep_fdat"):
            current = self.deep_fdat(current)
        current = self.biformer(current)
        results = [self.layer_blocks[-1](current)]
        for index in range(len(source) - 2, -1, -1):
            lateral = self.inner_blocks[index](source[index])
            if str(index) in self.frequency_refiners:
                lateral = self.frequency_refiners[str(index)](lateral)
            top_down = self.carafe(current)
            # ResNet padding may yield odd-sized maps for arbitrary input sizes.
            top_down = top_down[..., :lateral.shape[-2], :lateral.shape[-1]]
            if top_down.shape[-2:] != lateral.shape[-2:]:
                raise RuntimeError("CARAFE output is smaller than the lateral feature")
            current = lateral + top_down
            results.insert(0, self.layer_blocks[index](current))
        if self.extra_blocks is not None:
            results, names = self.extra_blocks(results, source, names)
        return OrderedDict(zip(names, results))


def build_model(variant="baseline", num_classes=31, input_size=320, shared_state=None, coco_state=None):
    if variant not in {"baseline", "paper", "paper_frequency", "paper_frequency_direct",
                       "paper_frequency_direct_static", "paper_frequency_direct_constant_gate",
                       "paper_frequency_direct_region", "paper_fdat", "paper_pooling"}:
        raise ValueError(variant)
    backbone = _resnet_fpn_extractor(
        resnet50(weights=None, norm_layer=FrozenBatchNorm2d),
        trainable_layers=3,
        returned_layers=[2, 3, 4],
        extra_blocks=LastLevelP6P7(256, 256),
    )
    model = RetinaNet(backbone, num_classes=91 if coco_state is not None else num_classes,
                      min_size=input_size, max_size=input_size,
                      score_thresh=0.005, nms_thresh=0.5, detections_per_img=100)
    if coco_state is not None:
        model.load_state_dict(coco_state, strict=True)
        # The author's train.py removes ONLY cls_logits, preserving pretrained
        # classification subnet convolutions. Replacing the whole head loses them.
        classifier = model.head.classification_head
        classifier.cls_logits = nn.Conv2d(256, 9 * num_classes, 3, padding=1)
        nn.init.normal_(classifier.cls_logits.weight, std=.01)
        nn.init.constant_(classifier.cls_logits.bias, -math.log(99.))
        classifier.num_classes = num_classes
    for layer in model.modules():
        if isinstance(layer, FrozenBatchNorm2d):
            layer.eps = 0.0
    if shared_state is not None:
        model.load_state_dict(shared_state, strict=True)
    if variant != "baseline":
        frequency = variant.removeprefix("paper_frequency_") if variant.startswith("paper_frequency_direct") else variant == "paper_frequency"
        model.backbone.fpn = PaperFPN(model.backbone.fpn, frequency=frequency)
        if variant in {"paper_fdat", "paper_pooling"}:
            model.backbone.fpn.deep_fdat = DeepSpectralPooling(spectral=variant == "paper_fdat")
    return model
