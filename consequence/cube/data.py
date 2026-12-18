"""Packed whole-episode Cube data, with measured T+1 sensor boundaries."""

from pathlib import Path

import numpy as np

from consequence.cube.common import PROPRIO_NAMES, load_json


def validate_episode(episode):
    rgb, proprio, command = (np.asarray(episode[k]) for k in ("rgb", "proprio", "command"))
    if rgb.dtype != np.uint8 or rgb.ndim != 4 or rgb.shape[-1] != 3 or rgb.shape[1] != rgb.shape[2]:
        raise ValueError("RGB must contain square uint8 measured observations")
    if proprio.shape != (len(rgb), 20) or command.shape != (len(rgb) - 1, 5):
        raise ValueError("Expected T+1 measured RGB/self-observations and T applied commands")
    if len(command) < 1 or not np.isfinite(proprio).all() or not np.isfinite(command).all():
        raise ValueError("Episode is empty or contains nonfinite measured values")
    if np.max(np.abs(command)) > 1.000001:
        raise ValueError("Command exceeds the released normalized actuator bounds")
    if np.asarray(episode["goal_rgb"]).shape != rgb.shape[1:]:
        raise ValueError("Goal RGB geometry disagrees with observed RGB")
    return len(rgb)


def load_episode(path):
    with np.load(path, allow_pickle=False) as source:
        result = {key: source[key] for key in ("rgb", "goal_rgb", "proprio", "command")}
    validate_episode(result)
    return result


class TrainingCorpus:
    """Only the policy inputs and labels leave the episode reader."""
    def __init__(self, path):
        path = Path(path)
        self.root = path if path.is_dir() else path.parent
        self.metadata = load_json(self.root / "corpus.json" if path.is_dir() else path)
        if self.metadata["format"] != "visual_cube_corpus_v1":
            raise ValueError("Unsupported Cube corpus")
        self.normalization = self.metadata["normalization"]
        self.lengths = tuple(item["length"] for item in self.metadata["episodes"])

    def __len__(self):
        return len(self.lengths)

    def episode(self, index):
        episode = load_episode(self.root / self.metadata["episodes"][index]["path"])
        if episode["rgb"].shape != (self.lengths[index], 224, 224, 3):
            raise ValueError("Expected 224px RGB for every observation")
        return episode

    def collate(self, indices):
        episodes = [self.episode(index) for index in indices]
        if not episodes:
            raise ValueError("Cannot collate an empty episode batch")
        rows = []
        for episode in episodes:
            length = len(episode["rgb"])
            command = np.zeros((length, 5), np.float32)
            command[:-1] = episode["command"]
            previous = np.zeros_like(command)
            previous[1:] = episode["command"]
            previous_valid = np.ones((length, 1), bool)
            previous_valid[0] = False
            next_rgb = np.zeros_like(episode["rgb"])
            next_rgb[:-1] = episode["rgb"][1:]
            next_proprio = np.zeros_like(episode["proprio"])
            next_proprio[:-1] = episode["proprio"][1:]
            move = np.arange(length) < length - 1
            rows.append({"rgb": episode["rgb"], "proprio": episode["proprio"],
                         "command": command, "previous_command": previous,
                         "previous_command_valid": previous_valid, "next_rgb": next_rgb,
                         "next_proprio": next_proprio, "move_mask": move,
                         "stop_target": np.where(move, -1.0, 1.0).astype(np.float32)})
        result = {key: np.concatenate([row[key] for row in rows]) for key in rows[0]}
        result["lengths"] = tuple(len(episode["rgb"]) for episode in episodes)
        result["goal_rgb"] = np.stack([episode["goal_rgb"] for episode in episodes])
        return result


def normalization(episodes):
    values = np.concatenate([np.asarray(episode["proprio"], np.float64) for episode in episodes])
    mean = np.mean(values, axis=0)
    scale = np.maximum(np.sqrt(np.mean((values - mean) ** 2, axis=0)), 1e-3)
    return {"proprio_mean": mean.tolist(), "proprio_scale": scale.tolist(),
            "proprio_names": list(PROPRIO_NAMES), "source": "training observations only"}
