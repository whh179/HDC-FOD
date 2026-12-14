"""Detail-enhanced difference-convolution adaptation, Chen et al., TIP2024.

Device/dtype-neutral mathematical implementation; no original hard-coded CUDA.
The output is one conv2d using a differentiable sum of five effective kernels.
Source and deliberate placement differences: literature/deconv_20261017/PROVENANCE.md.
"""
import torch
from torch import nn
from torch.nn import functional as F
from fod_borrowed_modules import BorrowedP2
from fod_c2_tuning import build_c2_tuned

DE_PREFIX='backbone.fpn.small_detail_p2.deconv.'


class DetailEnhancedConv(nn.Module):
    def __init__(self,channels=64):
        super().__init__()
        self.cd=nn.Conv2d(channels,channels,3,padding=1,bias=True)
        self.hd=nn.Conv1d(channels,channels,3,padding=1,bias=True)
        self.vd=nn.Conv1d(channels,channels,3,padding=1,bias=True)
        self.ad=nn.Conv2d(channels,channels,3,padding=1,bias=True)
        self.vanilla=nn.Conv2d(channels,channels,3,padding=1,bias=True)
        center=torch.eye(9)
        center[4]-=1
        angle=torch.eye(9)-torch.eye(9)[[3,0,1,6,4,2,7,8,5]]
        horizontal=torch.zeros(9,3)
        horizontal[[0,3,6],torch.arange(3)]=1
        horizontal[[2,5,8],torch.arange(3)]=-1
        vertical=torch.zeros(9,3)
        vertical[[0,1,2],torch.arange(3)]=1
        vertical[[6,7,8],torch.arange(3)]=-1
        for name,matrix in [('center',center),('angle',angle),('horizontal',horizontal),('vertical',vertical)]:
            self.register_buffer(name,matrix)

    def component_kernels(self):
        with torch.autocast(self.cd.weight.device.type,enabled=False):
            shape=self.cd.weight.shape
            pairs=[(self.cd,self.center),(self.hd,self.horizontal),
                   (self.vd,self.vertical),(self.ad,self.angle)]
            kernels=[F.linear(conv.weight.flatten(2),matrix).reshape(shape) for conv,matrix in pairs]
            return kernels+[self.vanilla.weight]

    def equivalent_kernel(self):
        kernels=self.component_kernels()
        weight=sum(kernels[1:],kernels[0])
        bias=self.cd.bias+self.hd.bias+self.vd.bias+self.ad.bias+self.vanilla.bias
        return weight,bias

    def forward(self,features):
        weight,bias=self.equivalent_kernel()
        return F.conv2d(features,weight,bias,padding=1)


class DetailEnhancedP2(BorrowedP2):
    def __init__(self,deploy=False):
        super().__init__(dysample=False,pki=False,lsk=True)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(15159)
            difference=DetailEnhancedConv(64)
        if deploy:
            self.deconv=nn.Conv2d(64,64,3,padding=1,bias=True)
            weight,bias=difference.equivalent_kernel()
            with torch.no_grad():
                self.deconv.weight.copy_(weight)
                self.deconv.bias.copy_(bias)
        else:
            self.deconv=difference

    def forward(self,c2,p3):
        semantic=F.interpolate(p3,size=c2.shape[-2:],mode='bilinear',align_corners=False)
        detail=self.detail(c2)
        detail=detail+F.relu(self.deconv(detail))
        detail=detail+.01*self.lsk(detail)
        return semantic+self.project(detail)


def build_deconv_candidate(classes=31,input_size=480,*,deploy=False,
                           dysample=False,pki=False,lsk=True):
    if dysample or pki or not lsk:
        raise ValueError('Retain original LSK+C2 configuration')
    model=build_c2_tuned(classes,input_size,dysample=False,pki=False,lsk=True)
    old=model.backbone.fpn.small_detail_p2
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(6064)
        branch=DetailEnhancedP2(deploy=deploy)
    assert all(torch.equal(value,branch.state_dict()[key]) for key,value in old.state_dict().items())
    model.backbone.fpn.small_detail_p2=branch
    return model


def check_deconv():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(15159)
        module=DetailEnhancedConv(8).double()
        image=torch.randn(2,8,12,15,dtype=torch.double,requires_grad=True)
        actual=module(image)
        components=module.component_kernels()
        biases=[module.cd.bias,module.hd.bias,module.vd.bias,module.ad.bias,module.vanilla.bias]
        reference=sum(F.conv2d(image,kernel,bias,padding=1) for kernel,bias in zip(components,biases))
        error=float((actual-reference).abs().max().detach())
        assert error<1e-10
        actual.square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0
                   for p in module.parameters())
        weight,bias=module.equivalent_kernel()
        folded=nn.Conv2d(8,8,3,padding=1,bias=True).double()
        with torch.no_grad():
            folded.weight.copy_(weight)
            folded.bias.copy_(bias)
        assert torch.equal(actual.detach(),folded(image).detach())
        assert torch.isfinite(module(torch.zeros_like(image))).all()
    return {'five_branch_sum_error_FP64':error,'one_conv_fold_exact':True,
            'all_difference_branch_gradients_finite_nonzero':True,'zero_input_finite':True,
            'additional_optimizer_updates':0}
