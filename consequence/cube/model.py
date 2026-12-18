"""D512 image-goal policy with command, telemetry, STOP and next-frame training."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from consequence.stack import HybridStack


WIDTH = 512
ENCODER_CHUNK = 8
IMAGE_CHUNK = 16


class SquaredReLU(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return F.relu(x).square()


class FrameEncoder(nn.Module):
    """Scratch ResNet-18, per-image GroupNorm and a learned 512-coordinate map."""
    def __init__(self):
        super().__init__()
        from torchvision.models import resnet18
        network = resnet18(weights=None, norm_layer=lambda c: nn.GroupNorm(8, c))
        self.spatial = nn.Sequential(*list(network.children())[:-2], nn.Flatten(1))
        # Preserve the initialization draw order of the published run.
        nn.Linear(512 * 2 * 2, WIDTH)
        self.projection = nn.Linear(512 * 7 * 7, WIDTH)

    def forward(self, rgb: Tensor) -> Tensor:
        images = rgb.permute(0, 3, 1, 2).float().div(255)
        return self.projection(self.spatial(images.contiguous(memory_format=torch.channels_last)))


class ResidualBlock(nn.Module):
    def __init__(self, hidden_width=2376):
        super().__init__()
        up, down = nn.Linear(WIDTH, hidden_width), nn.Linear(hidden_width, WIDTH)
        nn.init.normal_(up.weight, std=WIDTH ** -0.5)
        nn.init.normal_(down.weight, std=(2 / (3 * hidden_width)) ** 0.5)
        nn.init.zeros_(up.bias)
        nn.init.zeros_(down.bias)
        self.branch = nn.Sequential(nn.LayerNorm(WIDTH), up, SquaredReLU(), down)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.branch(x)


class SpatialDecoder(nn.Module):
    """Decode the same features used for actions, with no encoder skips."""
    def __init__(self):
        super().__init__()
        nn.Linear(WIDTH, 128 * 4 * 4)  # Preserve the convolution initialization draws.
        layers = []
        for source, target in zip((128, 64, 32, 16), (64, 32, 16, 8), strict=True):
            layers.extend((nn.Upsample(scale_factor=2, mode="nearest"),
                           nn.Conv2d(source, target, 3, padding=1),
                           nn.GroupNorm(8, target), SquaredReLU()))
        self.layers = nn.Sequential(*layers, nn.Conv2d(8, 3, 1))
        self.seed = nn.Linear(WIDTH, 128 * 14 * 14)

    def forward(self, x: Tensor) -> Tensor:
        seed = self.seed(x).reshape(-1, 128, 14, 14)
        return self.layers(seed.contiguous(memory_format=torch.channels_last))


class CubePolicy(nn.Module):
    def __init__(self, proprio_mean, proprio_scale):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            self.core = HybridStack(width=WIDTH)
        mean = torch.as_tensor(proprio_mean, dtype=torch.float32)
        scale = torch.as_tensor(proprio_scale, dtype=torch.float32)
        if (mean.shape != (20,) or scale.shape != (20,) or (scale <= 0).any()
                or not torch.isfinite(mean).all() or not torch.isfinite(scale).all()):
            raise ValueError("Expected 20 finite means and positive sensor scales")
        self.register_buffer("proprio_mean", mean)
        self.register_buffer("proprio_scale", scale)
        self.vision = FrameEncoder().to(memory_format=torch.channels_last)
        self.ingress = nn.Sequential(nn.Linear(1050, WIDTH), SquaredReLU(), nn.Linear(WIDTH, WIDTH))
        self.hidden = nn.Sequential(ResidualBlock(), ResidualBlock())
        self.scalar = nn.Linear(WIDTH, 26)
        self.image = SpatialDecoder().to(memory_format=torch.channels_last)

    def compile_components(self):
        options = {"emulate_precision_casts": True}
        self.encode_chunk = torch.compile(self.encode_chunk, dynamic=False, fullgraph=True, options=options)
        self.decode_chunk = torch.compile(self.decode_chunk, dynamic=False, fullgraph=True, options=options)
        self.core.compile(dynamic=False, fullgraph=False)

    def normalize(self, value):
        return (value - self.proprio_mean) / self.proprio_scale

    def encode_chunk(self, rgb, goal=None, proprio=None, previous=None, valid=None):
        with torch.autocast(device_type=rgb.device.type, dtype=torch.bfloat16, enabled=rgb.is_cuda):
            visual = self.vision(rgb).float()
        if goal is None:
            return visual
        return self.ingress(torch.cat((visual, goal, self.normalize(proprio),
                                       previous.masked_fill(~valid, 0), valid.to(visual.dtype)), dim=-1))

    def encode(self, rgb, *inputs):
        """Pad to fixed CNN chunks even when stepping through a single trial."""
        outputs = []
        for first in range(0, len(rgb), ENCODER_CHUNK):
            real = min(ENCODER_CHUNK, len(rgb) - first)
            values = tuple(F.pad(x[first:first + real], (0, 0) * (x.ndim - 1) + (0, ENCODER_CHUNK - real))
                           for x in (rgb, *inputs))
            result = (checkpoint(self.encode_chunk, *values, use_reentrant=False, preserve_rng_state=False)
                      if torch.is_grad_enabled() else self.encode_chunk(*values))
            outputs.append(result[:real])
        return torch.cat(outputs)

    def decode_chunk(self, x, *, predict_image=True):
        features = self.hidden(x)
        scalar = self.scalar(features)
        if not predict_image:
            return scalar, None
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
            image = self.image(features).float()
        return scalar, image

    def _errors(self, state, target, move):
        scalar, image = self.decode_chunk(state)
        target = target[move].permute(0, 3, 1, 2).float().div(255)
        errors = image.new_zeros(len(state))
        errors[move] = (image[move] - target).square().mean(dim=(1, 2, 3))
        return scalar, errors

    def losses(self, batch):
        """Backpropagate through all 20 observations, masking terminal physical targets."""
        if batch["lengths"] != (20,) * 16:
            raise ValueError("Expected a batch of 16 complete, 20-observation episodes")
        move = batch["move_mask"]
        goal = self.encode(batch["goal_rgb"]).repeat_interleave(20, dim=0)
        encoded = self.encode(batch["rgb"], goal, batch["proprio"], batch["previous_command"],
                              batch["previous_command_valid"])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            states = checkpoint(self.core, encoded.reshape(16, 20, WIDTH),
                                use_reentrant=False, preserve_rng_state=False)
        outputs, image_sum = [], states.new_zeros(())
        for features, target, mask in zip(states.flatten(0, 1).split(IMAGE_CHUNK),
                                          batch["next_rgb"].split(IMAGE_CHUNK),
                                          move.split(IMAGE_CHUNK), strict=True):
            scalar, errors = checkpoint(self._errors, features, target, mask,
                                        use_reentrant=False, preserve_rng_state=False)
            outputs.append(scalar)
            image_sum = image_sum + errors.sum()
        prediction = torch.cat(outputs)
        command = (prediction[move, :5] - batch["command"][move]).square().mean()
        proprio = (prediction[move, 5:25] - self.normalize(batch["next_proprio"][move])).square().mean()
        image = image_sum / move.sum()
        stop = (prediction[:, 25] - batch["stop_target"]).square().mean()
        return {"total": command + proprio + image + .04 * stop, "command_mse": command,
                "proprio_normalized_mse": proprio, "rgb_mse": image, "stop_mse": stop}

    @torch.no_grad()
    def online_step(self, rgb, proprio, previous, valid, goal_features, carry=None):
        encoded = self.encode(rgb, goal_features, proprio, previous, valid)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            features, carry = self.core.step(encoded.contiguous(), carry)
        scalar, _ = self.decode_chunk(features, predict_image=False)
        return {"command": scalar[:, :5].clamp(-1, 1), "stop": scalar[:, 25],
                "next_proprio": scalar[:, 5:25] * self.proprio_scale + self.proprio_mean}, carry


def from_checkpoint(path):
    """Load either the raw policy state or a training checkpoint. Both include sensor buffers."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = state.get("model", state)
    model = CubePolicy(state["proprio_mean"], state["proprio_scale"])
    model.load_state_dict(state, strict=True)
    return model.eval()
