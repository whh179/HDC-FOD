"""Reusable author modules, with provenance and individually switchable placement.

DySample: Wenze Liu et al., ICCV 2023, MIT (unaltered author implementation).
InceptionBottleneck/PKI: Xinhao Cai et al., CVPR 2024, Apache-2.0.
LSKblock: Yuxuan Li et al., ICCV 2023 / IJCV 2024, CC-BY-NC-4.0.
Fixed source snapshots and complete licenses: literature/small_object_modules_20261017/.

PKI/LSK class bodies are loaded from the reviewed snapshot AST, excluding all
repository imports. Only MMCV/MMEngine wrappers for the specific PKI arguments
are replaced with ordinary torch modules. No full-backbone reproduction claim.
"""
import ast
import importlib.util
import math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from fod_foreground_p2 import ForegroundP2,build_foreground_p2,PREFIX

SOURCES=Path(__file__).resolve().parent/'literature/small_object_modules_20261017'
spec=importlib.util.spec_from_file_location('fod_official_dysample',SOURCES/'dysample_official.py')
dy_source=importlib.util.module_from_spec(spec)
spec.loader.exec_module(dy_source)
DySample=dy_source.DySample

class _BaseModule(nn.Module):
    def __init__(self,init_cfg=None):
        super().__init__()
        if init_cfg is not None:raise ValueError('Only default author init_cfg supported')

class _ConvModule(nn.Sequential):
    """Subset needed by the selected PKI module: conv -> BN -> SiLU."""
    def __init__(self,in_channels,out_channels,kernel_size,stride=1,padding=0,dilation=1,
                 groups=1,norm_cfg=None,act_cfg=None):
        layers=[nn.Conv2d(in_channels,out_channels,kernel_size,stride,padding,dilation,
                          groups=groups,bias=norm_cfg is None)]
        if norm_cfg is not None:
            if norm_cfg['type']!='BN':raise ValueError(norm_cfg)
            layers.append(nn.BatchNorm2d(out_channels,eps=norm_cfg.get('eps',1e-5),
                                         momentum=norm_cfg.get('momentum',.1)))
        if act_cfg is not None:
            if act_cfg['type']!='SiLU':raise ValueError(act_cfg)
            layers.append(nn.SiLU(inplace=True))
        super().__init__(*layers)

def _autopad(kernel,padding=None,dilation=1):
    return padding if padding is not None else dilation*(kernel-1)//2

def _load_classes(filename,names):
    tree=ast.parse((SOURCES/filename).read_text(encoding='utf-8'))
    nodes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in names]
    assert {n.name for n in nodes}==set(names)
    namespace={'torch':torch,'nn':nn,'BaseModule':_BaseModule,'ConvModule':_ConvModule,
               'autopad':_autopad,'make_divisible':lambda x,d:int(math.ceil(x/d)*d),
               'Optional':__import__('typing').Optional,'Sequence':__import__('typing').Sequence}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(SOURCES/filename),'exec'),namespace)
    return {n:namespace[n] for n in names}

PKIInception=_load_classes('pkinet_official.py',['CAA','InceptionBottleneck'])['InceptionBottleneck']
LSKblock=_load_classes('lsknet_official.py',['LSKblock'])['LSKblock']

class BorrowedP2(ForegroundP2):
    def __init__(self,dysample=True,pki=False,lsk=False):
        super().__init__(mode='plain')
        self.use_dysample=dysample
        self.use_pki=pki
        self.use_lsk=lsk
        # Keep the old C2 detail encoder/project initialization identical.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7075)
            if dysample:self.upsampler=DySample(256,scale=2,style='lp',groups=4,dyscope=False)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(8086)
            if pki:self.pki=PKIInception(64,64,with_caa=False)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(9097)
            if lsk:self.lsk=LSKblock(64)

    def forward(self,c2,p3):
        if self.use_dysample:
            semantic=self.upsampler(p3)[...,:c2.shape[-2],:c2.shape[-1]]
            if semantic.shape[-2:]!=c2.shape[-2:]:raise RuntimeError('P2 upsampling shape mismatch')
        else:
            semantic=F.interpolate(p3,size=c2.shape[-2:],mode='bilinear',align_corners=False)
        detail=self.detail(c2)
        if self.use_pki:detail=self.pki(detail)
        if self.use_lsk:
            # Integration residual uses the small 1e-2 scale of author LSKNet blocks.
            # This placement/residual is our adaptation, not an unchanged whole LSKNet.
            detail=detail+.01*self.lsk(detail)
        return semantic+self.project(detail)

def build_borrowed_p2(classes=31,input_size=480,dysample=True,pki=False,lsk=False):
    model=build_foreground_p2(classes,input_size,mode='plain')
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(6064)
        model.backbone.fpn.small_detail_p2=BorrowedP2(dysample,pki,lsk)
    return model

def check_borrowed_modules():
    torch.set_num_threads(4)
    x=torch.randn(2,256,8,9,requires_grad=True)
    dy=DySample(256)
    with torch.no_grad():
        dy.offset.weight.zero_();dy.offset.bias.zero_()
    expected=F.interpolate(x,scale_factor=2,mode='bilinear',align_corners=False)
    actual=dy(x)
    error=float((actual-expected).abs().max().detach())
    assert error<1e-5
    actual.square().mean().backward()
    assert dy.offset.weight.grad is not None and dy.offset.weight.grad.abs().sum()>0
    for flags in [(True,False,False),(False,True,False),(False,False,True),(True,True,True)]:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(6064);block=BorrowedP2(*flags)
        with torch.no_grad():block.project.weight.normal_(std=.01)
        c2=torch.randn(2,256,16,18,requires_grad=True)
        p3=torch.randn(2,256,8,9,requires_grad=True)
        y=block(c2,p3)
        assert y.shape==c2.shape and torch.isfinite(y).all()
        y.square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in block.parameters())
    return {'dy_zero_offset_bilinear_max_error':error,'all_three_switches_and_combination_gradients':True,
            'additional_optimizer_updates':0}
