"""Torch-only replay and training helpers, matching the frozen implementation."""
import numpy as np
import torch
from .io import METRICS
from .model import Fusion2

def make_model(shared=False):
    return Fusion2(16,32,fixed_kernel=True,separate_axes=not shared,residual=True,gate_mode='mlp',gate_bias=0.,gate_std=.01)

def tensorize(a,device='cpu'):
    return {k:torch.as_tensor(v,dtype=torch.bool if v.dtype==bool else torch.float32,device=device) for k,v in a.items()}

def pick(b,ix):return {k:v[ix] for k,v in b.items()}

def scores(pred,b):
    err=(pred-b['y'])@b['rot'].transpose(1,2)
    err=err*torch.stack([b['east_scale'],torch.ones_like(b['east_scale'])],dim=-1)[:,None]
    norm=torch.linalg.vector_norm(err,dim=-1);count=b['valid'].sum(1)
    ade=(norm*b['valid']).sum(1)/count
    fde=norm.gather(1,(count-1).unsqueeze(1)).squeeze(1)
    ax=((err@b['rot']).abs()*b['valid'][...,None]).sum(1)/count[:,None]
    return torch.column_stack([ade,fde,ax])

def load_weights(model,path):
    with np.load(path,allow_pickle=False) as z:
        model.load_state_dict({k:torch.from_numpy(z[k].copy()) for k in z.files},strict=True)
    return model

@torch.no_grad()
def predict(model,b,ix):
    model.eval();values=[]
    for group in np.array_split(ix,max(1,int(np.ceil(len(ix)/128)))):
        values.append(model(pick(b,group))[0].cpu())
    return torch.cat(values)
