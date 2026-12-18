"""Next-frame supervision for the standalone Push-T hybrid."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .model import PushTPolicy, ReLUSquared, WIDTH


IMAGE_CHUNK = 16


class ImageDecoder(nn.Module):
    """Decode a linear RGB image solely from the shared control feature."""

    def __init__(self):
        super().__init__()
        self.seed = nn.Linear(WIDTH, 128 * 7 * 7)
        stages = []
        for channels in (128, 64, 32, 16):
            stages.extend((nn.Upsample(scale_factor=2, mode="nearest"),
                           nn.Conv2d(channels, channels // 2, 3, padding=1),
                           nn.GroupNorm(8, channels // 2), ReLUSquared()))
        self.spatial = nn.Sequential(*stages)
        self.rgb = nn.Conv2d(8, 3, 1)

    def forward(self, feature):
        seed = self.seed(feature).reshape(-1, 128, 7, 7)
        return self.rgb(self.spatial(seed.contiguous(memory_format=torch.channels_last)))


class ImagePolicy(PushTPolicy):
    """Train on XY, STOP and successor RGB. Inherited step() only runs the scalar readout."""

    def __init__(self):
        super().__init__()
        self.decoder.image = ImageDecoder().to(memory_format=torch.channels_last)

    def compile_components(self):
        super().compile_components()
        self._decode = torch.compile(self._decode, dynamic=False, fullgraph=True,
                                     options={"emulate_precision_casts": True})

    def _decode(self, condition):
        feature = self.decoder.hidden(condition)
        scalar = self.decoder.head(feature)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=condition.is_cuda):
            return scalar, self.decoder.image(feature)

    def _loss_chunk(self, condition, target, frames, coverage, rows):
        # Saved inputs reference the packed batch. Recompute both readouts and the
        # pixel reduction together so RGB activations never span the full episode.
        real = len(condition)
        scores, prediction = self._decode(F.pad(condition, (0, 0, 0, IMAGE_CHUNK - real)))
        move = target[:, 15] < 0
        errors = (scores[:real].float() - target.float()).square()
        physical = errors[:, :15].masked_fill(~move[:, None], 0).sum(dim=0)
        stop = errors[:, 15].sum()

        # Terminal rows point to themselves with zero weight. The preceding MOVE
        # still predicts the terminal frame, including at a chunk boundary.
        successor = rows + move.long()
        weight = coverage[successor].float().masked_fill(~move[:, None, None], 0)
        truth = frames[successor].permute(0, 3, 1, 2).float() / 255
        mass = weight.sum(dim=(1, 2))

        def weighted_sum(image):
            squared = (image - truth).square().mean(dim=1)
            return ((squared * weight).sum(dim=(1, 2)) / mass.masked_fill(mass == 0, 1)).sum()

        image = weighted_sum(prediction[:real].float())
        with torch.no_grad():
            copied = weighted_sum(frames[rows].permute(0, 3, 1, 2).float() / 255)
            flat = weighted_sum(0.5)
        return physical, stop, image, copied, flat, mass.sum()

    def image_loss(self, condition, targets, rgb, coverage, lengths):
        """Packed lane-major rows include exactly one terminal observation per episode."""
        rows = len(condition)
        moves = rows - len(lengths)
        if (moves < 1 or targets.shape != (rows, 16) or rgb.shape != (rows, 112, 112, 3)
                or rgb.dtype != torch.uint8 or coverage.shape != (rows, 112, 112)):
            raise ValueError("Expected aligned control, RGB and fractional coverage targets")
        indices = torch.arange(rows, device=condition.device)
        totals = None
        for start in range(0, rows, IMAGE_CHUNK):
            chunk = slice(start, start + IMAGE_CHUNK)
            sums = checkpoint(self._loss_chunk, condition[chunk], targets[chunk], rgb,
                              coverage.detach(), indices[chunk], use_reentrant=False,
                              preserve_rng_state=False)
            totals = sums if totals is None else tuple(a + b for a, b in zip(totals, sums, strict=True))
        physical, stop, image, copied, flat, mass = totals
        physical, stop, image = physical / moves, stop / rows, image / moves
        # The 13 successor coordinates remain diagnostics with zero loss coefficient.
        control = (physical[:2].sum() + stop) / 15
        return {"total": control + image, "control_total": control.detach(),
                "command_mse": physical[:2].mean().detach(), "stop_mse": stop.detach(),
                "pusher_mse": physical[2:8].mean().detach(), "block_mse": physical[8:].mean().detach(),
                "image_mse": image.detach(), "copy_current_frame_mse": copied / moves,
                "flat_half_rgb_mse": flat / moves, "target_coverage_mean": mass / (moves * 112 * 112)}

    def forward(self, rgb, telemetry, indices, lengths, targets, coverage):
        """Checkpoint the CNN in 64-frame chunks and backpropagate through every real tick."""
        output = self.encode_sequence(rgb, telemetry, indices, lengths)
        condition = output.flatten(0, 1).index_select(0, indices)
        return self.image_loss(condition, targets, rgb, coverage, lengths)
