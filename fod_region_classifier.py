"""Training-only spatial ROI class supervision; no image restoration or teacher."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import roi_align


class RegionClassifier(nn.Module):
    def __init__(self, classes=31):
        super().__init__()
        self.embedding = nn.Sequential(nn.Flatten(), nn.Linear(256*3*3, 128), nn.ReLU())
        self.class_vectors = nn.Parameter(torch.randn(classes, 128)*.01)

    def forward(self, regions):
        z = F.normalize(self.embedding(regions), dim=1, eps=1e-6)
        return 10.*F.linear(z, F.normalize(self.class_vectors, dim=1, eps=1e-6))


def region_classification_loss(features, resized_targets, original_targets, head):
    """Real transform coordinates, P3 stride8, spatial3x3; small-source boxes weight2."""
    regions, labels, weights = [], [], []
    for index, (target, original) in enumerate(zip(resized_targets, original_targets)):
        boxes = target['boxes']
        if not len(boxes):
            continue
        regions.append(torch.cat([boxes.new_full((len(boxes), 1), index), boxes], 1))
        labels.append(target['labels'])
        source = original['boxes']
        small = (source[:, 2:]-source[:, :2]).prod(1) < 1024
        weights.append(1.+small.float())
    if not regions:
        return features.sum()*0, {'regions': 0, 'small_regions': 0, 'correct': 0}
    # FP32 ROIAlign and cosine logits avoid half-precision normalization issues.
    with torch.autocast(features.device.type, enabled=False):
        pooled = roi_align(features.float(), torch.cat(regions).float(), output_size=3,
                           spatial_scale=1/8, sampling_ratio=2, aligned=True)
        y, w = torch.cat(labels), torch.cat(weights)
        logits = head(pooled)
        loss = (F.cross_entropy(logits, y, reduction='none')*w).sum()/w.sum()
    return loss, {'regions': len(y), 'small_regions': int((w > 1).sum()),
                  'correct': int((logits.argmax(1) == y).sum())}


def check_gradient_and_coordinates():
    torch.manual_seed(4042)
    head = RegionClassifier(3)
    feature = torch.randn(2, 256, 12, 12, requires_grad=True)
    original = [{'boxes': torch.tensor([[5., 5., 15., 15.]]), 'labels': torch.tensor([1])},
                {'boxes': torch.tensor([[0., 0., 50., 50.]]), 'labels': torch.tensor([2])}]
    resized = [{'boxes': t['boxes']*1.6, 'labels': t['labels']} for t in original]
    loss, counts = region_classification_loss(feature, resized, original, head)
    loss.backward()
    assert counts['regions'] == 2 and counts['small_regions'] == 1
    assert feature.grad is not None and torch.isfinite(feature.grad).all() and feature.grad.abs().sum() > 0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())
    # Left/right crop locations sample distinct coordinate-ramp values.
    ramp = torch.arange(12.).view(1, 1, 1, 12).expand(1, 1, 12, 12).contiguous()
    crops = roi_align(ramp, torch.tensor([[0., 8., 8., 24., 24.], [0., 56., 8., 72., 24.]]),
                      output_size=3, spatial_scale=1/8, aligned=True)
    assert crops[1].mean() > crops[0].mean()+4
    return {'feature_gradient_finite_nonzero': True, 'roi_coordinate_check': True, 'counts': counts}
