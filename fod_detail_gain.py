"""Two stronger residual controls; register without modifying frozen old sources."""
from fod_detail_layout import LAYOUTS, build_layout_candidate

GAIN_VARIANTS = {'deconv_gain15_c2_tune': ('standard', 1.5),
                 'deconv_gain2_c2_tune': ('standard', 2.)}
for name, specification in GAIN_VARIANTS.items():
    if name in LAYOUTS and LAYOUTS[name] != specification:
        raise ValueError('Conflicting layout registration')
    LAYOUTS[name] = specification


def build_gain_candidate(*args, variant, **kwargs):
    if variant not in GAIN_VARIANTS:
        raise ValueError(variant)
    return build_layout_candidate(*args, variant=variant, **kwargs)
