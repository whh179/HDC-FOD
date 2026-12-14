"""Explicit fine-tuning policy for P2's C2 source, not a new network module."""
from fod_borrowed_modules import build_borrowed_p2

def build_c2_tuned(classes=31,input_size=480,dysample=False,pki=False,lsk=False):
    model=build_borrowed_p2(classes,input_size,dysample,pki,lsk)
    model.backbone.body.layer1.requires_grad_(True)
    return model
