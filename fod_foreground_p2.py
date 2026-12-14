"""Proposed stride-4 FOD branch; no trained performance claim.

Preserves existing P3-P7 keys/weights. Gate supervision is coarse box foreground,
not visibility or pixel segmentation. The bias-free detail projection prevents
the old unconditional residual-bias shortcut, but does not guarantee useful detail.
"""
from collections import OrderedDict
import math
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.detection.anchor_utils import AnchorGenerator
from retinanet_fod_reproduction import build_model

PREFIX='backbone.fpn.small_detail_p2.'

class ForegroundP2(nn.Module):
    def __init__(self, mode='foreground', channels=256, hidden=64):
        super().__init__()
        if mode not in ['foreground','plain']:
            raise ValueError(mode)
        self.mode=mode
        self.detail=nn.Sequential(nn.Conv2d(channels,hidden,1,bias=False),nn.GroupNorm(8,hidden),nn.SiLU(),
                                  nn.Conv2d(hidden,hidden,3,padding=1,groups=hidden,bias=False),
                                  nn.GroupNorm(8,hidden),nn.SiLU())
        self.project=nn.Conv2d(hidden,channels,1,bias=False)
        nn.init.zeros_(self.project.weight)
        if mode=='foreground':
            self.semantic=nn.Sequential(nn.Conv2d(channels,hidden,1,bias=False),nn.GroupNorm(8,hidden),nn.SiLU())
            self.gate=nn.Sequential(nn.Conv2d(hidden*2,16,1),nn.SiLU(),nn.Conv2d(16,1,1))
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.zeros_(self.gate[-1].bias)
        self.training_gate_logits=None

    def forward(self,c2,p3):
        semantic=F.interpolate(p3,size=c2.shape[-2:],mode='bilinear',align_corners=False)
        detail=self.detail(c2)
        if self.mode=='foreground':
            logits=self.gate(torch.cat([detail,self.semantic(semantic)],dim=1))
            self.training_gate_logits=logits if self.training else None
            gate=logits.sigmoid()
        else:
            gate=1.
            self.training_gate_logits=None
        return semantic+gate*self.project(detail)

    def foreground_loss(self,targets,image_sizes):
        if self.training_gate_logits is None:
            raise RuntimeError('Foreground loss requires a training forward of foreground mode.')
        logits=self.training_gate_logits.float()
        if len(targets)!=logits.shape[0]:raise ValueError('Batch mismatch')
        losses=[]
        for i,(target,(height,width)) in enumerate(zip(targets,image_sizes)):
            h=min(math.ceil(height/4),logits.shape[-2]);w=min(math.ceil(width/4),logits.shape[-1])
            foreground=torch.zeros((h,w),device=logits.device,dtype=torch.bool)
            for box in target['boxes'].detach():
                x1,y1,x2,y2=(box/4).tolist()
                left=max(0,min(w,math.floor(x1)));right=max(0,min(w,math.ceil(x2)))
                top=max(0,min(h,math.floor(y1)));bottom=max(0,min(h,math.ceil(y2)))
                foreground[top:bottom,left:right]=True
            values=F.binary_cross_entropy_with_logits(logits[i,0,:h,:w],foreground.float(),reduction='none')
            # Equal positive/negative means avoid a trivial all-background optimum.
            terms=[values[mask].mean() for mask in [foreground,~foreground] if bool(mask.any())]
            losses.append(torch.stack(terms).mean())
        return torch.stack(losses).mean()

def build_foreground_p2(classes=31,input_size=480,mode='foreground'):
    model=build_model('paper',classes,input_size)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(6064)
        model.backbone.fpn.small_detail_p2=ForegroundP2(mode)
    cache={}
    def capture(_module,_inputs,output):cache['c2']=output
    def prepend(_module,_inputs,outputs):
        p2=model.backbone.fpn.small_detail_p2(cache.pop('c2'),outputs['0'])
        return OrderedDict([('p2',p2),*outputs.items()])
    model.backbone.body.layer1.register_forward_hook(capture)
    model.backbone.fpn.register_forward_hook(prepend)
    sizes=((16,int(16*2**(1/3)),int(16*2**(2/3))),)+model.anchor_generator.sizes
    model.anchor_generator=AnchorGenerator(sizes,((.5,1.,2.),)*len(sizes))
    return model
