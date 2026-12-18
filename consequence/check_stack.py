"""Run the standalone stack on a selected CUDA device before training."""

import json

import torch
from torch.utils.checkpoint import checkpoint

from .stack import HybridStack, WIDTH


def qualify() -> dict:
    """Check full BPTT, right padding and equivalence to stateful online inference."""
    torch.manual_seed(17)
    stack = HybridStack().cuda()
    # Cross a GDN chunk boundary and include an entirely inactive batch lane.
    lengths = torch.tensor([73, 29, 0], device="cuda")
    x = torch.randn(3, 73, WIDTH, device="cuda", requires_grad=True)
    valid = torch.arange(73, device="cuda") < lengths[:, None]
    stack.compile(dynamic=False, fullgraph=False)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = checkpoint(stack, x, lengths, use_reentrant=False, preserve_rng_state=False)
        # Avoid a squared norm objective, which is nearly constant after RMSNorm.
        loss = y[0, -1, 0] + y[1, 28, 1]
    loss.backward()
    if torch.count_nonzero(y[~valid]) or torch.count_nonzero(x.grad[~valid]):
        raise AssertionError("Padding leaked outputs or gradients")
    if not x.grad.isfinite().all() or not (x.grad[:2, 0].norm(dim=-1) > 0).all():
        raise AssertionError("Missing or nonfinite gradient into the first observation")
    gradients = [p.grad for p in stack.parameters()]
    if any(g is None for g in gradients) or not torch.stack([g.isfinite().all() for g in gradients]).all():
        raise AssertionError("Incomplete or nonfinite parameter gradients")
    stack.eval()
    carry = None
    online = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for frame in x.detach().unbind(1):
            z, carry = stack.step(frame, carry)
            online.append(z)
        repeated, _ = stack.step(x.detach()[:, 0])
        torch.testing.assert_close(repeated, online[0], rtol=1e-5, atol=1e-5)
        target = y.detach()[valid]
        delta = torch.stack(online, dim=1)[valid] - target
        relative_error = (delta.norm() / target.norm()).item()
    # Chunked BF16 training and one-step recurrent kernels round differently.
    if not relative_error < 0.03:
        raise AssertionError(f"Online/sequence relative error {relative_error:.6g}")
    return {
        "parameters": sum(p.numel() for p in stack.parameters()),
        "first_tick_grad_norms": x.grad[:2, 0].norm(dim=-1).tolist(),
        "online_sequence_relative_error": relative_error,
        "online_sequence_max_abs_error": delta.abs().max().item(),
        "compiled_checkpointed_backward": True,
        "padding_and_cold_reset": True,
    }


if __name__ == "__main__":
    print(json.dumps(qualify(), indent=2))
