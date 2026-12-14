"""Controlled layouts of already attributed DEConv/LSK, not new modules."""
import torch
from torch.nn import functional as F
from fod_deconv import DetailEnhancedP2, build_deconv_candidate, check_deconv

LAYOUTS = {
    'deconv_no_lsk_c2_tune': ('no_lsk', 1.),
    'lsk_before_deconv_c2_tune': ('attention_first', 1.),
    'deconv_half_c2_tune': ('standard', .5),
    'deconv_quarter_c2_tune': ('standard', .25),
}


class DetailLayoutP2(DetailEnhancedP2):
    def __init__(self, variant, deploy=False):
        super().__init__(deploy=deploy)
        self.layout, self.deconv_scale = LAYOUTS[variant]
        if self.layout == 'no_lsk':
            del self.lsk
            self.use_lsk = False

    def forward(self, c2, p3):
        semantic = F.interpolate(p3, size=c2.shape[-2:], mode='bilinear', align_corners=False)
        detail = self.detail(c2)
        if self.layout == 'attention_first':
            detail = detail + .01 * self.lsk(detail)
        detail = detail + self.deconv_scale * F.relu(self.deconv(detail))
        if self.layout == 'standard':
            detail = detail + .01 * self.lsk(detail)
        return semantic + self.project(detail)


def build_layout_candidate(classes=31, input_size=480, *, variant, deploy=False,
                            dysample=False, pki=False, lsk=None):
    layout, _ = LAYOUTS[variant]
    if dysample or pki or (lsk is not None and lsk != (layout != 'no_lsk')):
        raise ValueError('Inconsistent layout flags')
    model = build_deconv_candidate(classes, input_size, deploy=deploy)
    old = model.backbone.fpn.small_detail_p2
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(6064)
        branch = DetailLayoutP2(variant, deploy=deploy)
    assert all(torch.equal(v, branch.state_dict()[k]) for k, v in old.state_dict().items()
               if not (layout == 'no_lsk' and k.startswith('lsk.')))
    model.backbone.fpn.small_detail_p2 = branch
    return model


def check_layout(variant):
    checks = check_deconv()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(6064)
        branch = DetailLayoutP2(variant)
        expected = 169088 if branch.layout == 'no_lsk' else 180422
        assert sum(p.numel() for p in branch.parameters()) == expected
        with torch.no_grad(): branch.project.weight.normal_(std=.01)
        c2 = torch.randn(2, 256, 16, 18, requires_grad=True)
        p3 = torch.randn(2, 256, 8, 9, requires_grad=True)
        output = branch(c2, p3)
        assert output.shape == c2.shape and torch.isfinite(output).all()
        output.square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
                   for p in branch.parameters())
    checks.update(layout=branch.layout, deconv_scale=branch.deconv_scale,
                  layout_entire_P2_parameters=expected, LSK_removed=branch.layout == 'no_lsk',
                  net_extra_parameters_vs_DEConv=expected-180422,
                  entire_branch_gradients_finite_nonzero=True)
    return checks
