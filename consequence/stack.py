"""Experimental Push-T and Cube controller using PyTorch GRUs and Flash Linear Attention.

Gated DeltaNet-2 (Hatamizadeh, Choi and Kautz): https://arxiv.org/abs/2605.22791
FLA layer, kernels, cache and fused normalization (Yang, Zhang, Li and contributors):
https://github.com/fla-org/flash-linear-attention/tree/v0.6.1

Train on right-padded episodes and decode one measured observation at a time.
Use CUDA BF16 autocast around both entry points. The residual stream is FP32.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from fla.layers.gdn2 import GatedDeltaNet2
from fla.models.cache_utils import Cache
from fla.modules import FusedRMSNormGated
from torch import Tensor, nn


WIDTH = 512
EPS = 1e-5


class Carry(NamedTuple):
    memory: Cache
    hidden: tuple[Tensor, ...]


def _feedforward(width: int) -> nn.Sequential:
    return nn.Sequential(
        nn.RMSNorm(width, eps=EPS),
        nn.Linear(width, 2 * width, bias=False),
        nn.GELU(),
        nn.Linear(2 * width, width, bias=False),
    )


class _Block(nn.Module):
    def __init__(self, index: int, width: int):
        super().__init__()
        self.gdn_norm = nn.RMSNorm(width, eps=EPS)
        self.gdn = GatedDeltaNet2(
            hidden_size=width, num_heads=width // 128, head_dim=128, expand_v=1.0,
            use_short_conv=True, conv_size=4, layer_idx=index, norm_eps=EPS,
        )
        # Use the reference GDN-2 Swish output gate. FLA 0.6.1 defaults to sigmoid.
        self.gdn.o_norm = FusedRMSNormGated(128, activation="swish", eps=EPS)
        self.ffn1 = _feedforward(width)
        self.gru_norm = nn.RMSNorm(width, eps=EPS)
        self.gru = nn.GRU(width, width, batch_first=True)
        self.ffn2 = _feedforward(width)

    def forward(self, x: Tensor, memory: Cache | None = None, hidden: Tensor | None = None):
        delta, _, _ = self.gdn(
            self.gdn_norm(x), past_key_values=memory, use_cache=memory is not None,
        )
        x = x + delta
        x = x + self.ffn1(x)
        delta, hidden = self.gru(self.gru_norm(x), hidden)
        x = x + delta
        return x + self.ffn2(x), hidden


class HybridStack(nn.Module):
    """Two independent GDN-2/FFN/GRU/FFN blocks with zero episode state."""

    def __init__(self, width: int = WIDTH):
        super().__init__()
        if width != WIDTH:
            raise ValueError("Expected a width of 512")
        self.width = width
        self.blocks = nn.ModuleList(_Block(index, width) for index in range(2))
        self.readout_norm = nn.RMSNorm(width, eps=EPS)

    def forward(self, x: Tensor, lengths: Tensor | None = None) -> Tensor:
        """Process [batch, time, width] with full temporal gradients and no cached state."""
        if x.ndim != 3 or x.shape[2] != self.width:
            raise ValueError(f"Expected [batch, time, {self.width}] input")
        x = x.float()
        # All mixers are causal and training discards final states. Right padding
        # keeps a constant shape without packing or truncating any real prefix.
        if lengths is not None:
            if lengths.shape != (x.shape[0],):
                raise ValueError("Expected one length per episode")
            pad = torch.arange(x.shape[1], device=x.device) >= lengths.to(x.device)[:, None]
            x = x.masked_fill(pad[..., None], 0)
        for block in self.blocks:
            x, _ = block(x)
        result = self.readout_norm(x)
        if lengths is not None:
            result = result.masked_fill(pad[..., None], 0)
        return result

    @torch.no_grad()
    def step(self, x: Tensor, carry: Carry | None = None) -> tuple[Tensor, Carry]:
        """Advance all lanes by one tick in eval mode. Use None to start a new batch.

        The returned carry owns both GRU states and the mutable GDN-2 cache,
        including the three causal convolution histories in each layer.
        """
        if x.ndim != 2 or x.shape[1] != self.width:
            raise ValueError(f"Expected [batch, {self.width}] input")
        memory = Cache() if carry is None else carry.memory
        states = []
        x = x.float().unsqueeze(1)
        for index, block in enumerate(self.blocks):
            hidden = None if carry is None else carry.hidden[index]
            x, hidden = block(x, memory, hidden)
            states.append(hidden)
        return self.readout_norm(x[:, 0]), Carry(memory, tuple(states))
