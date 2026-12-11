"""Round-2 gate variants.

`p2_model.py` is frozen: its sha256 is recorded in the pilot protocol. This module
adds the variants needed to decide whether the gate can switch at all.

Default arguments reproduce `p2_model.Fusion` bit-for-bit (see `parity()`), so the
old arms stay comparable.

Two gate families:

* ``mlp``  - the original 67-input two-head perceptron, now with a configurable
  initial bias and initial weight scale.
* ``mono`` - one logistic per physical axis, three parameters each:
  ``w(d, h) = sigmoid(a0 - softplus(t1) * log1p(d/30) + a2 * log1p(h/30))``.
  The decay in ``d`` is imposed, not learned, so the weight is strictly
  decreasing in the AIS delay by construction (constraint C1). Free to shift
  level (``a0``) and to react to the horizon (``a2``).
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .p2_model import AISBranch, mlp


class MonotoneGate(nn.Module):
    def __init__(self, axes=2, tau=30.0, init_decay=0.1):
        super().__init__()
        self.tau = tau
        self.a0 = nn.Parameter(torch.zeros(axes))
        # softplus(theta) == init_decay
        theta = math.log(math.expm1(init_decay))
        self.theta = nn.Parameter(torch.full((axes,), theta))
        self.a2 = nn.Parameter(torch.zeros(axes))

    def forward(self, delta, h):
        # delta: (B,) or (B,1); h: (B,) or (B,H) -> logits (B, H, axes) (or (B,1,axes))
        d = torch.log1p(delta / self.tau)
        hh = torch.log1p(h / self.tau)
        while d.dim() < 3:
            d = d.unsqueeze(-1)
        while hh.dim() < 3:
            hh = hh.unsqueeze(-1)
        slope = -F.softplus(self.theta)
        return (self.a0.view(1, 1, -1) + slope.view(1, 1, -1) * d
                + self.a2.view(1, 1, -1) * hh)


class Fusion2(nn.Module):
    def __init__(self, width=32, hidden=64, fixed_kernel=False, gate_time='separate',
                 separate_axes=True, residual=True, gate_mode='mlp',
                 gate_bias=3.0, gate_std=0.0, no_delta=False):
        super().__init__()
        # Construction order must match p2_model.Fusion for the parity check.
        self.ais = AISBranch(width, hidden, fixed_kernel)
        self.video_in = nn.Linear(5, width)
        self.video_conv = nn.ModuleList([nn.Conv1d(width, width, 9, dilation=d) for d in (1, 2, 4, 8)])
        self.video_decoder = mlp(width + 2, hidden, 2)
        self.gate_mode = gate_mode
        self.separate_axes = separate_axes
        self.residual = residual
        self.gate_time = gate_time
        self.no_delta = no_delta
        nn.init.zeros_(self.video_decoder[-1].weight)
        nn.init.zeros_(self.video_decoder[-1].bias)
        if gate_mode == 'mono':
            self.mono = MonotoneGate()
        else:
            assert gate_mode == 'mlp'
            self.gate = nn.ModuleList([mlp(2 * width + 3, 16, 1) for _ in range(2)])
            for head in self.gate:
                if gate_std > 0:
                    nn.init.normal_(head[-1].weight, 0.0, gate_std)
                else:
                    nn.init.zeros_(head[-1].weight)
                nn.init.constant_(head[-1].bias, gate_bias)

    @torch.no_grad()
    def project_decays(self):
        for layer in self.ais.conv:
            layer.decay.clamp_(min=0)

    def _context(self, b, a, vv, d_v):
        h = b['h']
        delta = b['delta'].expand_as(h)
        timing = torch.stack([torch.log1p(delta / 30), torch.log1p(h / 30)], dim=-1)
        if self.gate_time == 'sum':
            gate_time = torch.stack([torch.log1p((delta + h) / 30), torch.zeros_like(h)], dim=-1)
        else:
            gate_time = timing
        if self.no_delta:
            # Gate blind to the report delay: tests whether C1 contributes anything.
            gate_time = torch.stack([torch.zeros_like(h), gate_time[..., 1]], dim=-1)
        difference = torch.linalg.vector_norm(b['ba'] - d_v, dim=-1, keepdim=True)
        return torch.cat([gate_time, torch.log1p(difference / 30),
                          a[:, None].expand(-1, h.shape[1], -1),
                          vv[:, None].expand(-1, h.shape[1], -1)], dim=-1)

    def forward(self, b, source_only=False, force_weight=None, return_weight=False):
        h = b['h']
        delta = b['delta'].expand_as(h)
        timing = torch.stack([torch.log1p(delta / 30), torch.log1p(h / 30)], dim=-1)
        a, r_a = self.ais(b, timing)
        d_a = b['ba'] + r_a if self.residual else r_a
        if source_only:
            return d_a, r_a, None

        mv = b['mv'][:, None]
        v = self.video_in(b['xv']).transpose(1, 2) * mv
        for layer in self.video_conv:
            v = (v + F.silu(layer(F.pad(v, (8 * layer.dilation[0], 0))))) * mv
        last = torch.where(b['mv'], torch.arange(v.shape[-1], device=v.device), -1).max(dim=1).values
        vv = v.transpose(1, 2)[torch.arange(len(v), device=v.device), last]
        r_v = self.video_decoder(torch.cat([vv[:, None].expand(-1, h.shape[1], -1), timing], dim=-1)) * 30
        d_v = b['bv'] + r_v if self.residual else r_v

        if self.gate_mode == 'mono':
            logits = self.mono(delta, h)
        else:
            context = self._context(b, a, vv, d_v)
            logits = torch.cat([gate(context) for gate in self.gate], dim=-1)
        if not self.separate_axes:
            logits = logits.mean(dim=-1, keepdim=True).expand_as(logits)

        if force_weight is not None:
            weight = torch.full_like(logits, float(force_weight))
        else:
            weight = logits.sigmoid()
        pred = weight * d_a + (1 - weight) * d_v
        if return_weight:
            return pred, torch.stack([r_a, r_v], dim=-1), logits, weight
        return pred, torch.stack([r_a, r_v], dim=-1), logits
