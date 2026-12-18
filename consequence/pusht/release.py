"""Read the pinned PhysiCalWorld release. Pixel observations come from replay."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from consequence.config import load_json_object


RELEASE_ID = "physical-world/physical-world-dataset-release"
DATA_REVISION = "9fd6e9d195a8a779386e15bf08a939ffbd7f0740"
RELEASE_MANIFEST = "pusht/fresh_iid/manifest.json"
RELEASE_RECIPE = "dinowm_fresh_policy_iid_v1"
RELEASE_DATA_IDENTITY = "4ebad14c6428c7e282449821abfe2f80daaac1a4c373e90e3d75763865dccd54"
EPISODES_PER_COG = 101
EPISODES_PER_SHARD = 5 * EPISODES_PER_COG
TRAIN_COG_IDS = range(5001, 5136)
HELD_OUT_COG_IDS = range(5136, 5151)


@dataclass(frozen=True)
class Shard:
    index: int
    path: str
    mask_path: str | None
    split: str
    cog_seeds: tuple[int, ...]


@dataclass(frozen=True)
class EpisodeRef:
    episode_id: int
    shard: str
    local_id: int
    cog_seed: int
    reset_seed: int
    noise_seed: int
    split: str


@dataclass(frozen=True)
class Episode:
    ref: EpisodeRef
    state: np.ndarray
    action: np.ndarray
    agent_vel: np.ndarray
    cog_local_normed: np.ndarray

    def __len__(self):
        return len(self.action)

    @property
    def executed_action(self):
        """Reproduce the collector's float32 round-trip through servo units."""
        pusher = self.state[:, :2].astype(np.float32, copy=False)
        command = self.action.astype(np.float32, copy=False)
        return pusher + ((command - pusher) / np.float32(30)) * np.float32(30)


def release_initial_state(reset_seed: int) -> np.ndarray:
    """Recreate the collector's input to reset, before the 100 Hz settling step."""
    rng = np.random.default_rng(reset_seed)
    return np.array([
        rng.integers(50, 450), rng.integers(50, 450),
        rng.integers(100, 400), rng.integers(100, 400),
        rng.uniform(-np.pi, np.pi), 0.0, 0.0,
    ])


class PushTRelease:
    """Inspect the official manifest and open only locally available Zarr shards."""

    def __init__(self, manifest_path: Path | str):
        self.path = Path(manifest_path)
        metadata = load_json_object(self.path)
        self.manifest_sha256 = sha256(self.path.read_bytes()).hexdigest()
        expected = {"schema_version": 1, "recipe": RELEASE_RECIPE, "episodes": 15150,
                    "train_episodes": 13635, "validation_episodes": 1515}
        for key, value in expected.items():
            received = metadata.get(key)
            if type(received) is not type(value) or received != value:
                raise ValueError(f"{self.path}: {key} must equal {value!r}")

        raw_shards = metadata.get("shards")
        if not isinstance(raw_shards, list) or len(raw_shards) != 30:
            raise ValueError(f"{self.path}: expected the 30 released shards")
        shards = []
        for index, raw in enumerate(raw_shards):
            first = TRAIN_COG_IDS.start + index * 5
            seeds = tuple(range(first, first + 5))
            split = "train" if first in TRAIN_COG_IDS else "validation"
            mask = f"masks/shard_{index:02d}_mask.zarr" if split == "validation" else None
            shard = Shard(index, f"rollouts/shard_{index:02d}.zarr", mask, split, seeds)
            if (not isinstance(raw, dict) or raw.get("path") != shard.path
                    or "mask_path" not in raw or raw["mask_path"] != mask
                    or raw.get("split") != split or raw.get("cog_seeds") != list(seeds)
                    or any(type(seed) is not int for seed in raw["cog_seeds"])
                    or type(raw.get("episodes")) is not int or raw["episodes"] != EPISODES_PER_SHARD):
                raise ValueError(f"{self.path}: shards[{index}] disagrees with released membership")
            shards.append(shard)
        canonical = json.dumps(metadata, sort_keys=True, indent=2, allow_nan=False) + "\n"
        self.data_identity = sha256(canonical.encode("utf-8")).hexdigest()
        if self.data_identity != RELEASE_DATA_IDENTITY:
            raise ValueError(f"{self.path}: manifest content differs from the pinned PhysiCalWorld release")
        self.shards = tuple(shards)
        self._open_shards: dict[str, tuple] = {}

    def episode_ref(self, episode_id: int) -> EpisodeRef:
        if type(episode_id) is not int or not 0 <= episode_id < 30 * EPISODES_PER_SHARD:
            raise IndexError("Global episode ID is outside the released manifest")
        index, local_id = divmod(episode_id, EPISODES_PER_SHARD)
        shard = self.shards[index]
        cog_seed = shard.cog_seeds[local_id // EPISODES_PER_COG]
        return EpisodeRef(episode_id, shard.path, local_id, cog_seed,
                          603000 + episode_id, 703000 + episode_id, shard.split)

    def _shard(self, ref: EpisodeRef):
        if ref.shard not in self._open_shards:
            path = self.path.parent / ref.shard
            if not path.is_dir():
                raise FileNotFoundError(f"Released rollout shard is not available: {path}")
            try:
                import zarr
            except ImportError as error:
                raise RuntimeError("Reading released Push-T shards requires zarr and its numcodecs dependency") from error
            root = zarr.open_group(str(path), mode="r")
            ends = root["meta/episode_ends"][:]
            if (ends.shape != (EPISODES_PER_SHARD,) or not np.issubdtype(ends.dtype, np.integer)
                    or ends[0] <= 0 or np.any(ends[1:] <= ends[:-1])):
                raise ValueError(f"{path}: invalid cumulative episode ends")
            expected = {"img": (224, 224, 3), "state": (5,), "action": (2,), "base_action": (2,),
                        "agent_vel": (2,), "cog_seed": (), "reset_seed": (), "cog_local_normed": (2,)}
            for name, shape in expected.items():
                if root[f"data/{name}"].shape != (int(ends[-1]), *shape):
                    raise ValueError(f"{path}: invalid data/{name} shape")
            if root["data/img"].dtype != np.uint8:
                raise ValueError(f"{path}: data/img must be uint8")
            for name in ("noise_seed", "split"):
                if root[f"meta/{name}"].shape != (EPISODES_PER_SHARD,):
                    raise ValueError(f"{path}: invalid meta/{name} shape")
            self._open_shards[ref.shard] = root, ends
        return self._open_shards[ref.shard]

    def _episode_view(self, episode_id: int) -> Episode:
        ref = self.episode_ref(episode_id)
        root, ends = self._shard(ref)
        begin = int(ends[ref.local_id - 1]) if ref.local_id else 0
        end = int(ends[ref.local_id])
        data = root["data"]
        if (int(data["cog_seed"][begin]) != ref.cog_seed or int(data["reset_seed"][begin]) != ref.reset_seed
                or int(root["meta/noise_seed"][ref.local_id]) != ref.noise_seed
                or int(root["meta/split"][ref.local_id]) != int(ref.split == "validation")):
            raise ValueError(f"{ref.shard}: identity mismatch for global episode {episode_id}")
        return Episode(ref, data["state"][begin:end], data["action"][begin:end],
                       data["agent_vel"][begin:end], data["cog_local_normed"][begin])


@dataclass(frozen=True)
class SuccessfulEpisodeRef:
    ref: EpisodeRef
    length: int
    final_coverage: float
    noise_sigma: float


def episode_selection(
    release: PushTRelease, shard_indices: Sequence[int], *, clean_only: bool = False,
) -> tuple[SuccessfulEpisodeRef, ...]:
    """Enumerate successful episode metadata in released shard and episode order."""
    if not shard_indices or len(set(shard_indices)) != len(shard_indices):
        raise ValueError("Select at least one shard and list each shard once")
    result = []
    for index in sorted(shard_indices):
        if type(index) is not int or not 0 <= index < len(release.shards):
            raise ValueError(f"Invalid release shard index: {index}")
        offset = index * EPISODES_PER_SHARD
        root, ends = release._shard(release.episode_ref(offset))
        success, coverage, sigma = (root[path][:] for path in (
            "meta/success", "meta/final_coverage", "data/noise_sigma_px",
        ))
        if (success.shape != (EPISODES_PER_SHARD,) or not np.isin(success, (0, 1)).all()
                or coverage.shape != success.shape or not np.isfinite(coverage).all()
                or not ((coverage >= 0) & (coverage <= 1)).all()
                or sigma.shape != (ends[-1],) or not np.isfinite(sigma).all() or np.any(sigma < 0)):
            raise ValueError(f"Invalid success, terminal coverage or noise metadata in shard {index}")
        for row in np.flatnonzero(success):
            begin = 0 if row == 0 else int(ends[row - 1])
            end = int(ends[row])
            noise_sigma = float(sigma[begin])
            if not np.all(sigma[begin:end] == sigma[begin]):
                raise ValueError(f"Inconsistent noise metadata in episode {offset + row}")
            if clean_only and noise_sigma != 0.0:
                continue
            result.append(SuccessfulEpisodeRef(release.episode_ref(offset + int(row)),
                                               end - begin, float(coverage[row]), noise_sigma))
    return tuple(result)
