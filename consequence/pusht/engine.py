"""Shared training step for the disposable memory check and the cold curriculum."""
from __future__ import annotations

from time import perf_counter

import numpy as np
import torch

from .data import PushTData, joint_loss
from .model import PushTPolicy
from consequence.optim import build_optimizers


def supervision(config):
    kind = config.get("supervision", "kinematics")
    if kind not in ("kinematics", "next_frame", "command_stop_only"):
        raise ValueError(f"Unknown Push-T supervision {kind!r}")
    return kind


def lr_schedule(image):
    shared = ((1, 256, 2e-4), (257, 4096, 1e-4))
    if image:
        return shared + ((4097, 6144, 5e-5), (6145, 7168, 2.5e-5), (7169, 8192, 1e-5))
    return shared + ((4097, 5120, 5e-5),)


def learning_rate(step):
    # The two curricula are identical through the kinematic endpoint.
    return next(lr for start, end, lr in lr_schedule(True) if start <= step <= end)


def create_policy(kind):
    if kind == "next_frame":
        from .image_model import ImagePolicy
        model = ImagePolicy()
    elif kind in ("kinematics", "command_stop_only"):
        model = PushTPolicy()
    else:
        raise ValueError(f"Unknown Push-T supervision {kind!r}")
    model.supervision = kind
    return model


def prepare(config):
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires CUDA. Select a device with CUDA_VISIBLE_DEVICES.")
    kind = supervision(config)
    loader = PushTData
    if kind == "next_frame":
        from .image_data import ImagePushTData
        loader = ImagePushTData
    torch.manual_seed(17)
    model = create_policy(kind).cuda()
    model.compile_components()
    opts = build_optimizers(model)
    data = loader(config["reference"], config["release_manifest"], config["simulator"],
                  workers=config["workers"])
    return model, opts, data


def update(model, opts, batch, step):
    start = perf_counter()
    seed = np.random.SeedSequence([23, step]).generate_state(2, dtype=np.uint64)[0]
    torch.manual_seed(int(seed))
    for optimizer in opts.values():
        optimizer.zero_grad(set_to_none=True)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step)
    batch = batch.to("cuda")
    inputs = (batch.rgb, batch.telemetry, batch.indices, batch.lengths)
    if batch.coverage is not None:
        losses = model(*inputs, batch.targets, batch.coverage)
    else:
        losses = joint_loss(model(*inputs), batch.targets,
                            command_only=model.supervision == "command_stop_only")
    if not torch.isfinite(losses["total"]):
        raise FloatingPointError("Nonfinite training objective")
    losses["total"].backward()
    vision_norm = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in model.vision.parameters()]))
    if not torch.isfinite(vision_norm) or vision_norm <= 0:
        raise FloatingPointError("Missing or nonfinite vision credit")
    extra = {}
    if batch.coverage is not None:
        image_norm = torch.linalg.vector_norm(torch.stack(
            [p.grad.norm() for p in model.decoder.image.parameters()]))
        if not torch.isfinite(image_norm) or image_norm <= 0:
            raise FloatingPointError("Missing or nonfinite image decoder credit")
        extra["image_gradient_norm"] = image_norm.item()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    for optimizer in opts.values():
        optimizer.step()
    torch.cuda.synchronize()
    return dict(step=step, learning_rate=learning_rate(step), frames=len(batch.rgb),
                losses={name: value.detach().item() for name, value in losses.items()},
                gradient_norm=grad_norm.item(), vision_gradient_norm=vision_norm.item(),
                compute_seconds=perf_counter() - start, peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved(), free_bytes=torch.cuda.mem_get_info()[0],
                **extra)
