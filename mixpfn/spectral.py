"""Final SA05 components extracted from the pinned source."""
import math
import torch
from torch import nn
from torch.nn import functional as F

WIDTH = 192

class OrderedWindows(nn.Module):
    def __init__(self,wavelength_nm,n_windows=16):
        super().__init__()
        w=torch.as_tensor(wavelength_nm,dtype=torch.float64)
        assert w.ndim==1 and len(w)>n_windows and bool(torch.all(w[1:]>w[:-1]))
        edges=torch.linspace(float(w[0]),float(w[-1])+1e-8,n_windows+1,dtype=torch.float64)
        mapping=[]
        for j in range(n_windows):
            ids=torch.nonzero((w>=edges[j])&(w<edges[j+1]),as_tuple=False).flatten()
            assert len(ids)>=3,(j,len(ids))
            mapping.append(ids)
            self.register_buffer(f'ids_{j}',ids,persistent=True)
        self.n_windows=n_windows;self.n_bands=len(w)
        self.embed=nn.Sequential(nn.Linear(8,64),nn.GELU(),nn.Linear(64,64))

    def forward(self,raw):
        assert raw.ndim==2 and raw.shape[1]==self.n_bands and bool(torch.isfinite(raw).all())
        center=raw.mean(-1,keepdim=True);scale=raw.std(-1,keepdim=True,unbiased=False).clamp_min(1e-5)
        x=((raw-center)/scale).clamp(-20,20);vals=[]
        for j in range(self.n_windows):
            z=x.index_select(1,getattr(self,f'ids_{j}'));mid=z.shape[1]//2
            vals.append(torch.stack([z.mean(-1),z.std(-1,unbiased=False),z.min(-1).values,z.max(-1).values,
                z[:,0],z[:,mid],z[:,-1],z[:,0]-2*z[:,mid]+z[:,-1]],dim=-1))
        return self.embed(torch.stack(vals,dim=1))

class TokenCross(nn.Module):
    """A separate, learned token path into actual PFN hidden feature states."""
    def __init__(self):
        super().__init__();self.q=nn.Linear(WIDTH,64,bias=False);self.k=nn.Linear(64,64,bias=False)
        self.v=nn.Linear(64,64,bias=False);self.out=nn.Linear(64,WIDTH,bias=False);nn.init.zeros_(self.out.weight)
    def forward(self,h,tokens):
        assert h.ndim==4 and h.shape[0]==1 and len(tokens)==h.shape[1]
        q=self.q(h[0]);k=self.k(tokens);v=self.v(tokens)
        return h+self.out(torch.matmul(torch.softmax(torch.matmul(q,k.transpose(-1,-2))/8.,dim=-1),v)).unsqueeze(0)

class SA05(nn.Module):
    """Per-spectrum learnable latent mixture slots; no endmember claim."""
    def __init__(self,wave):
        super().__init__();self.windows=OrderedWindows(wave);self.slots=nn.Parameter(torch.randn(8,64)*.02)
        self.q=nn.Linear(64,64,bias=False);self.k=nn.Linear(64,64,bias=False);self.v=nn.Linear(64,64,bias=False);self.read=TokenCross()
    def forward(self,h,side):
        z=self.windows(side['ordered_raw'].to(device=h.device,dtype=h.dtype));q=self.q(self.slots).unsqueeze(0).expand(len(z),-1,-1)
        mix=torch.matmul(torch.softmax(torch.matmul(q,self.k(z).transpose(-1,-2))/8.,dim=-1),self.v(z))
        return self.read(h,mix)
