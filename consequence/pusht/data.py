"""Whole-episode Push-T batches. Only the current and next batch are live."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from consequence.config import load_json_object

if TYPE_CHECKING:
    from torch import Tensor


BATCH_SIZE = 16
TICKS = 301
FRAME_SIZE = 112


class Batch(NamedTuple):
    """Packed real frames and labels, with scatter indices into the padded [B,T] sequence."""

    rgb: Tensor
    telemetry: Tensor
    targets: Tensor
    indices: Tensor
    lengths: Tensor  # number of observations per lane, including the STOP observation
    coverage: Tensor | None = None  # Training-only spatial weights at each observed boundary.

    def to(self, device, *, non_blocking=False):
        return Batch(*(None if field is None else field.to(device, non_blocking=non_blocking)
                       for field in self))


def _xy(x):
    return x * (2.0 / 512.0) - 1.0


def _pose(pose):
    import torch

    angle = pose[..., 2:3]
    return torch.cat((_xy(pose[..., :2]), angle.sin(), angle.cos()), dim=-1)


def telemetry(pusher, held, present, goal):
    """Measured pusher XY and velocity, held command and presence, goal XY and yaw."""
    import torch

    return torch.cat((_xy(pusher[..., :2]), pusher[..., 2:4] / 128.0,
                      _xy(held).masked_fill(~present, 0.0), present.to(pusher.dtype),
                      _pose(goal)), dim=-1)


def _targets(command, successor, terminal):
    import torch

    pusher = successor[..., 6:10]
    accel = 100.0 * (command - pusher[..., :2]) - 20.0 * pusher[..., 2:]
    return torch.cat((_xy(command), _xy(pusher[..., :2]), pusher[..., 2:] / 128.0,
                      accel / 512.0, _pose(successor[..., :3]), successor[..., 3:5] / 128.0,
                      successor[..., 5:6], terminal.float().mul(2).sub(1)), dim=-1)


def joint_loss(prediction, targets, *, command_only=False):
    """Score STOP on every boundary. Keep the original XY scale when masking successors."""
    move = targets[:, 15] < 0
    error = (prediction.float() - targets.float()).square()
    physical = error[:, :15].masked_fill(~move[:, None], 0).sum(dim=0) / move.sum().clamp_min(1)
    stop = error[:, 15].mean()
    metrics = physical.detach()
    control = physical[:2].sum() / 15.0 if command_only else physical.mean()
    return {"total": control + stop / 15.0, "command_mse": metrics[:2].mean(),
            "pusher_mse": metrics[2:8].mean(), "block_mse": metrics[8:].mean(),
            "stop_mse": stop.detach()}


def _setup_worker(manifest, checkout, allow_ulp, image=False):
    # Each worker owns only a read-only release handle and a simulator factory.
    # Create neither CUDA contexts nor a collection of episode frames in workers.
    from .release import PushTRelease
    from .simulator import episode_replayer

    global _release, _replay, _allow_ulp
    _release = PushTRelease(manifest)
    _replay = episode_replayer(checkout, FRAME_SIZE, image)
    _allow_ulp = allow_ulp


def _capture(entry):
    from numcodecs import LZ4

    result = _replay(_release, entry, allow_one_ulp_replay_angle=_allow_ulp)
    episode = result.episode
    # Lossless compression for interprocess transfer only. Drop after unpacking.
    codec = LZ4()
    mask = codec.encode(result.coverage) if result.coverage is not None else None
    return codec.encode(result.rgb), mask, episode.golden_states, episode.commands, episode.goal_pose


def _collate(pool, entries, image):
    import torch
    from numcodecs import LZ4

    lengths = torch.tensor([entry.length + 1 for entry in entries], dtype=torch.long)
    rows = int(lengths.sum())
    rgb = np.empty((rows, FRAME_SIZE, FRAME_SIZE, 3), dtype=np.uint8)
    coverage = np.empty(rgb.shape[:-1], dtype=np.float16) if image else None
    states = np.empty((rows, 10), dtype=np.float32)
    held = np.zeros((rows, 2), dtype=np.float32)
    goals = np.empty((rows, 3), dtype=np.float32)
    first = 0
    codec = LZ4()
    for compressed, mask, observed, commands, goal in pool.map(_capture, entries):
        last = first + len(observed)
        codec.decode(compressed, out=rgb[first:last])
        if image:
            codec.decode(mask, out=coverage[first:last])
        states[first:last] = observed
        held[first + 1:last] = commands
        goals[first:last] = goal
        first = last
    lanes, ticks = torch.where(torch.arange(TICKS)[None, :] < lengths[:, None])
    terminal = ticks == lengths[lanes] - 1
    measured, current = torch.from_numpy(states), torch.from_numpy(held)
    # On the terminal observation the physical targets are masked placeholders.
    successor = torch.arange(rows) + (~terminal).long()
    features = telemetry(measured[:, 6:], current, (ticks > 0)[:, None], torch.from_numpy(goals))
    targets = _targets(current[successor], measured[successor], terminal[:, None])
    return Batch(torch.from_numpy(rgb), features, targets, lanes * TICKS + ticks, lengths,
                 torch.from_numpy(coverage) if image else None)


def _digest(ids):
    return sha256(np.asarray(ids, dtype="<u2").tobytes()).hexdigest()


def scheduled_ids(ids, seed):
    """Shuffle each epoch, drop the incomplete group, keep the first 16 of each 64."""
    schedule = []
    groups = len(ids) // 64
    if groups < 1:
        raise ValueError("Need at least 64 eligible training episodes")
    for epoch in range((8192 + groups - 1) // groups):
        order = np.random.default_rng([seed, epoch]).permutation(ids)
        rows = order[:groups * 64].reshape(groups, 64)
        schedule.extend(rows[:, :BATCH_SIZE].tolist())
    return schedule[:8192]


class PushTData:
    """Matched demonstration order. Replay only the batches requested."""

    image = False

    def __init__(self, reference, release_manifest, simulator_checkout, *, workers=4):
        from .release import PushTRelease, episode_selection

        recipe = load_json_object(reference)
        release = PushTRelease(release_manifest)
        reserved = set(recipe["reserved_episode_ids"])
        successes = episode_selection(release, [s.index for s in release.shards if s.split == "train"])
        self.entries = {
            e.ref.episode_id: e for e in successes
            if e.noise_sigma <= recipe["maximum_noise_sigma_px"] and e.ref.episode_id not in reserved
        }
        ids = list(self.entries)
        if len(ids) != 9139 or _digest(ids) != recipe["population_sha256"]:
            raise ValueError("Training population does not match the published selection")
        if any(not 1 <= e.length < TICKS or e.final_coverage <= .95 for e in self.entries.values()):
            raise ValueError("Invalid length or coverage for selected demonstration")
        schedule = scheduled_ids(ids, recipe["seed"])
        if _digest(schedule) != recipe["schedule_sha256"]:
            raise ValueError("Episode ordering differs from the matched training schedule")
        self.schedule = schedule if self.image else schedule[:5120]
        self.frame_counts = [sum(self.entries[i].length + 1 for i in row) for row in self.schedule]
        self.largest_step = self.frame_counts.index(max(self.frame_counts)) + 1
        self.workers = workers
        self._settings = (Path(release_manifest), Path(simulator_checkout), True)

    def batch(self, step):
        """Fetch a single real update by its one-based index."""
        (result,) = self.batches(step, step)
        return result

    def batches(self, start, stop):
        """Inclusive one-based update range, deterministic order and one batch of lookahead."""
        if not 1 <= start <= stop <= len(self.schedule):
            raise ValueError("Invalid update range")
        with ProcessPoolExecutor(max_workers=self.workers, mp_context=get_context("spawn"),
                                 initializer=_setup_worker, initargs=(*self._settings, self.image)) as workers:
            with ThreadPoolExecutor(max_workers=1) as prefetch:
                def request(step):
                    entries = [self.entries[i] for i in self.schedule[step - 1]]
                    return prefetch.submit(_collate, workers, entries, self.image)

                pending = request(start)
                for step in range(start, stop + 1):
                    batch = pending.result()
                    if step < stop:
                        pending = request(step + 1)
                    yield batch
