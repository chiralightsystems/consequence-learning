"""Local NorMuon variant and PyTorch AdamW for both tasks.

NorMuon (Zichong Li et al., 2025): https://arxiv.org/abs/2510.05491
Muon (Keller Jordan, 2024): https://github.com/KellerJordan/Muon
Rectangular normalization: https://github.com/KellerJordan/modded-nanogpt

After five Newton-Schulz steps we track one second moment per row for
tall or square matrices and per column for wide matrices. We then set
the update RMS to one before applying the aspect-ratio adjustment.
"""

from __future__ import annotations

import math
import struct

import torch
from torch import Tensor, nn


def _f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _orthogonalize(x: Tensor) -> Tensor:
    """Five Newton-Schulz steps using a Gram matrix on the shorter axis."""
    a, b, c = map(_f32, (3.4445, -4.7750, 2.0315))
    rows, columns = x.shape
    # The reference policy rounds square matrix operands to BF16 before FP32
    # products. Rectangular matrices keep their FP32 operands throughout.
    def operand(value: Tensor) -> Tensor:
        return value.bfloat16().float() if rows == columns else value

    for _ in range(5):
        z = operand(x)
        gram = z.T @ z if rows >= columns else z @ z.T
        g = operand(gram)
        polynomial = operand(c * (g @ g) + b * gram)
        x = a * x + (z @ polynomial if rows >= columns else polynomial @ z)
    return x


class NorMuon(torch.optim.Optimizer):
    """Per-matrix Nesterov momentum, orthogonalization and axis RMS scaling."""

    def __init__(self, params, *, lr=2e-4, weight_decay=0.001):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, betas=(0.95, 0.95), eps=1e-8))
        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim != 2 or p.dtype != torch.float32:
                    raise ValueError("NorMuon requires FP32 parameter matrices")

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = map(_f32, group["betas"])
            lr, decay, eps = map(_f32, (group["lr"], group["weight_decay"], group["eps"]))
            for p in group["params"]:
                grad = p.grad
                if grad is None:
                    continue
                if grad.is_sparse:
                    raise ValueError("NorMuon requires dense gradients")
                rows, columns = p.shape
                short, long = sorted((rows, columns))
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["momentum"] = torch.zeros_like(p)
                    state["axis_second_moment"] = p.new_zeros(long)
                momentum = state["momentum"]
                second = state["axis_second_moment"]
                with torch.autocast(device_type=p.device.type, enabled=False):
                    momentum.mul_(beta1).add_(grad, alpha=_f32(1 - beta1))
                    x = grad.mul(_f32(1 - beta1)).add(momentum, alpha=beta1)
                    x = _orthogonalize(x / (_f32(1.02) * x.square().sum().sqrt() + eps))

                    # Whiten along the long axis, then set the global RMS to one.
                    energy = x.square().sum(dim=1 if rows >= columns else 0)
                    second.mul_(beta2).add_(energy / short, alpha=_f32(1 - beta2))
                    variance = second.clamp_min(eps)
                    norm = (energy / variance).sum().clamp_min(eps).sqrt()
                    scale = variance.rsqrt() * (math.sqrt(rows * columns) / norm)
                    direction = x * (scale[:, None] if rows >= columns else scale[None, :])
                    aspect = _f32(math.sqrt(_f32(long / short)))
                    p.mul_(_f32(1 - _f32(lr * decay))).add_(direction, alpha=-_f32(lr * aspect))
                state["step"] += 1
        return loss


def build_optimizers(model: nn.Module) -> dict[str, torch.optim.Optimizer]:
    """Partition trainable parameters once. The trainer sets every group's LR."""
    groups = {
        "gru_ffn": dict(weight_decay=0.001),
        "value": dict(weight_decay=0.1),
        "core_bias": dict(weight_decay=0.0),
        "gru_ffn_norm": dict(weight_decay=0.001),
        "memory": dict(weight_decay=0.1),
        "external": dict(weight_decay=0.01, betas=(0.9, 0.999)),
    }
    for group in groups.values():
        group.update(params=[], param_names=[])
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if not name.startswith("core."):
            domain = "external"
        elif (getattr(p, "_no_weight_decay", False)
              or name.rsplit(".", 1)[-1].startswith("bias")
              or name.endswith((".A_log", ".dt_bias"))):
            domain = "core_bias"
        elif name.endswith(".gdn.v_proj.weight"):
            domain = "value"
        elif ".gdn." in name or ".gdn_norm." in name or ".readout_norm." in name:
            domain = "memory"
        else:
            domain = "gru_ffn" if p.ndim == 2 else "gru_ffn_norm"
        groups[domain]["params"].append(p)
        groups[domain]["param_names"].append(name)

    matrices = [groups.pop("gru_ffn"), groups.pop("value")]
    fused = all(p.is_cuda for group in groups.values() for p in group["params"])
    return {
        "normuon": NorMuon(matrices),
        "adamw": torch.optim.AdamW(list(groups.values()), lr=2e-4, betas=(0.9, 0.95), fused=fused),
    }
