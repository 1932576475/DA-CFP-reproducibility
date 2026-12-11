"""DA-CFP single-fold prototype. Each future query is decoded independently."""

import torch
from torch import nn
from torch.nn import functional as F


class TimeConv(nn.Module):
    def __init__(self, width, kernel=3):
        super().__init__()
        self.conv = nn.Conv1d(width, width, kernel)
        self.decay = nn.Parameter(torch.zeros(width))
        self.kernel = kernel

    def forward(self, x, times, valid):
        pad = self.kernel - 1
        past = F.pad(x * valid.unsqueeze(-1), (0, 0, pad, 0))
        pt = F.pad(times, (pad, 0))
        mask = F.pad(valid, (pad, 0))
        slots = past.unfold(1, self.kernel, 1)
        elapsed = (times.unsqueeze(-1) - pt.unfold(1, self.kernel, 1)).clamp_min(0)
        elapsed = elapsed * mask.unfold(1, self.kernel, 1)
        gain = torch.exp(-elapsed.unsqueeze(2) * self.decay.view(1, 1, -1, 1) / 30)
        out = torch.einsum('btik,oik->bto', slots * gain, self.conv.weight) + self.conv.bias
        return out * valid.unsqueeze(-1)


def mlp(n_in, hidden, n_out):
    return nn.Sequential(nn.Linear(n_in, hidden), nn.SiLU(), nn.Linear(hidden, n_out))


class AISBranch(nn.Module):
    def __init__(self, width, hidden, fixed_kernel=False):
        super().__init__()
        self.input = nn.Linear(9, width)
        self.conv = nn.ModuleList([TimeConv(width) for _ in range(2)])
        self.decoder = mlp(width + 2, hidden, 2)
        for layer in self.conv:
            layer.decay.requires_grad_(not fixed_kernel)
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)

    def forward(self, b, timing):
        valid = b['ma']
        x = self.input(b['xa']) * valid.unsqueeze(-1)
        for layer in self.conv:
            x = (x + F.silu(layer(x, b['ta'], valid))) * valid.unsqueeze(-1)
        state = x[:, -1]
        residual = self.decoder(torch.cat([state[:, None].expand(-1, timing.shape[1], -1), timing], dim=-1)) * 30
        return state, residual
