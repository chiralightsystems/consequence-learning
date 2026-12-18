"""One-frame, end-to-end PyTorch policy for Push-T control."""

from __future__ import annotations

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from torchvision.models import resnet18

from consequence.stack import HybridStack, WIDTH


class Vision(nn.Module):
    def __init__(self):
        super().__init__()
        backbone = resnet18(weights=None, norm_layer=lambda c: nn.GroupNorm(8, c))
        self.spatial = nn.Sequential(*list(backbone.children())[:-2], nn.Flatten(1))
        # The matched seed reserves a discarded four-coordinate projection.
        torch.rand(4 * (512 * 4 * 4 + 1))
        self.projection = nn.Linear(512 * 4 * 4, WIDTH)

    def forward(self, rgb):
        images = rgb.permute(0, 3, 1, 2).float() / 255
        return self.projection(self.spatial(images))


class ReLUSquared(nn.Module):
    def forward(self, x):
        return torch.relu(x).square()


class DecoderBlock(nn.Module):
    def __init__(self):
        super().__init__()
        up, down = nn.Linear(WIDTH, 2376), nn.Linear(2376, WIDTH)
        nn.init.normal_(up.weight, std=WIDTH**-.5)
        nn.init.normal_(down.weight, std=(2 / (3 * 2376))**.5)
        nn.init.zeros_(up.bias)
        nn.init.zeros_(down.bias)
        self.branch = nn.Sequential(nn.LayerNorm(WIDTH), up, ReLUSquared(), down)

    def forward(self, x):
        return x + self.branch(x)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Sequential(DecoderBlock(), DecoderBlock())
        self.head = nn.Linear(WIDTH, 16)

    def forward(self, x):
        return self.head(self.hidden(x))


class PushTPolicy(nn.Module):
    """RGB and measured pusher/goal features to 15 physical outputs and a STOP score."""

    def __init__(self):
        super().__init__()
        # Keep the sequence model's initialization independent of the visual layers.
        with torch.random.fork_rng(devices=[]):
            self.core = HybridStack()

        # Match the CPU RNG stream used to initialize the published models.
        # The offsets represent discarded draws from earlier model variants.
        # Keep parameter registration order independent of initialization order.
        torch.rand(6_847_760)
        decoder = Decoder()
        self.vision = Vision().to(memory_format=torch.channels_last)
        fusion = nn.Linear(525, WIDTH)
        # Only the 523 inputs used at inference are trainable. The original draw
        # reserved two columns between velocity and the prior command.
        with torch.random.fork_rng(devices=[]):
            first = nn.Linear(523, WIDTH)
        with torch.no_grad():
            first.weight.copy_(torch.cat([fusion.weight[:, :516], fusion.weight[:, 518:]], 1))
            first.bias.copy_(fusion.bias)
        self.encoder = nn.Sequential(first, ReLUSquared(), nn.Linear(WIDTH, WIDTH))
        self.decoder = decoder

    def compile_components(self):
        for module in (self.vision, self.encoder, self.core, self.decoder):
            module.compile(dynamic=False, fullgraph=module is not self.core)

    def _frames(self, images):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=images.is_cuda):
            return self.vision(images).float()

    def encode_sequence(self, rgb, telemetry, indices, lengths):
        """Pad after the CNN for fixed-shape temporal work."""
        rows = len(rgb)
        images = []
        for chunk in rgb.split(64):
            if len(chunk) < 64:
                chunk = nn.functional.pad(chunk, (0, 0, 0, 0, 0, 0, 0, 64 - len(chunk)))
            images.append(checkpoint(self._frames, chunk, use_reentrant=False, preserve_rng_state=False))
        fused = torch.cat((torch.cat(images)[:rows], telemetry), dim=-1)
        padded = fused.new_zeros((len(lengths) * 301, 523)).index_copy_(0, indices, fused)
        encoded = self.encoder(padded).view(len(lengths), 301, WIDTH)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=encoded.is_cuda):
            return checkpoint(self.core, encoded, lengths, use_reentrant=False, preserve_rng_state=False)

    def forward(self, rgb, telemetry, indices, lengths):
        temporal = self.encode_sequence(rgb, telemetry, indices, lengths)
        # FP32 readout. Padding never enters the loss or a later valid time step.
        scores = checkpoint(self.decoder, temporal.flatten(0, 1), use_reentrant=False,
                            preserve_rng_state=False)
        return scores.index_select(0, indices)

    @torch.no_grad()
    def step(self, rgb, telemetry, carry=None):
        encoded = self.encoder(torch.cat((self._frames(rgb), telemetry), dim=-1))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=encoded.is_cuda):
            residual, carry = self.core.step(encoded, carry)
        return self.decoder(residual.float()), carry
