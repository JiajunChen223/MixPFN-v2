"""Shared-window E01 from the frozen final model."""
import math
import torch
from torch import nn
from .interventions import E01, LAYOUT, WIDTH, DIM

class SharedWindowE01(E01):
    """E01 queries in-context states and explicit SA05 spectral windows."""
    def __init__(self,wave,n_outputs):
        super().__init__(wave,n_outputs)
        self.window_key=nn.Linear(DIM,DIM,bias=False)
        self.window_value=nn.Linear(DIM,DIM,bias=False)
        # Initially identical to E01 even if its output is already nonzero.
        nn.init.zeros_(self.window_key.weight);nn.init.zeros_(self.window_value.weight)

    def forward(self,h,side):
        if not isinstance(h,torch.Tensor) or h.ndim!=4 or h.shape[0]!=1 or h.shape[-1]!=WIDTH:
            raise ValueError('expected [1, support+5Q, feature, 192]')
        if side.get('e01_layout')!=LAYOUT:raise RuntimeError('E01 5Q layout is missing')
        n,q=int(side['n_support']),int(side['e01_query_count'])
        if n<2 or q<1 or h.shape[1]!=n+5*q:raise ValueError('support/5Q mismatch')
        raw=side['ordered_raw'];z=side.get('_shared_window_tokens')
        if raw.ndim!=2 or tuple(raw.shape)!=(n+5*q,len(self.wave_nm)):
            raise ValueError('E01 ordered side mismatch')
        if not isinstance(z,torch.Tensor) or tuple(z.shape)!=(q,4,DIM) or not bool(torch.isfinite(z).all()):
            raise ValueError('missing original-query SA05 window tokens')
        target=h[0,:,-1,:];original=target[n:n+q]
        views=target[n+q:].reshape(4,q,WIDTH).transpose(0,1)
        diff=original[:,None,:]-views
        coords=self.positions.to(device=h.device,dtype=h.dtype)[None,:,None].expand(q,-1,-1)
        feat=torch.cat((diff,coords),dim=-1)
        key=self.k(feat)+self.window_key(z)
        val=self.v(feat)+self.window_value(z)
        weights=((self.q(original)[:,None,:]*key).sum(-1)/math.sqrt(DIM)).softmax(-1)
        delta=self.out((weights[...,None]*val).sum(1))
        revised=torch.cat((target[:n],original+delta,target[n+q:]),dim=0)
        return torch.cat((h[:,:,:-1,:],revised[None,:,None,:]),dim=2)
