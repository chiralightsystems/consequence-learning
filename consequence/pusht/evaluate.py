"""Closed-loop Push-T scoring for the standalone PyTorch policy.

The simulator alone sees the block pose, physics and measured goal coverage.
The policy consumes an RGB frame, its own telemetry, held command and goal.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import fmean
from time import perf_counter

import numpy as np
import torch

from .release import EPISODES_PER_SHARD, HELD_OUT_COG_IDS, PushTRelease, episode_selection
from .simulator import (CONTROL_HZ, RELEASE_REVISION, released_simulator_factory, goal_coverage,
                        _GoldenSimulator, golden_simulator_factory, load_golden_episode)
from .data import telemetry


_BATCH = 16
_SIZE = 112
_THRESHOLD = 0.95

# Preserve selection and order without requiring the original large rollout files.
# Each line in the broad cohort samples one of the 15 held-out mass distributions.
PANEL = {
    "heldout_physics": [13635, 13736, 13837, 13938, 14039],
    "seen_episodes": [0, 101, 202, 303, 405],
    "unseen_episodes_same_physics": [19, 113, 255, 313, 422],
}
COHORT = {"heldout_physics": [
    13684, 13690, 13663, 13636, 13701, 13672, 13671, 13643, 13687, 13699,
    13781, 13749, 13767, 13755, 13764, 13750, 13744, 13774, 13789, 13769,
    13890, 13860, 13894, 13875, 13898, 13897, 13896, 13901, 13883, 13853,
    13952, 14005, 13958, 13999, 14003, 13963, 13978, 13965, 13998, 13977,
    14074, 14090, 14050, 14059, 14108, 14098, 14069, 14102, 14097, 14072,
    14151, 14161, 14141, 14175, 14146, 14199, 14144, 14182, 14159, 14192,
    14245, 14281, 14308, 14273, 14251, 14267, 14271, 14250, 14277, 14293,
    14400, 14361, 14393, 14356, 14408, 14349, 14392, 14369, 14379, 14377,
    14505, 14479, 14476, 14497, 14513, 14466, 14499, 14487, 14460, 14457,
    14567, 14571, 14562, 14613, 14565, 14576, 14582, 14581, 14556, 14608,
    14702, 14693, 14698, 14647, 14696, 14715, 14662, 14657, 14697, 14711,
    14778, 14785, 14772, 14758, 14780, 14811, 14786, 14812, 14782, 14792,
    14857, 14866, 14893, 14867, 14871, 14914, 14908, 14881, 14906, 14875,
    15001, 14953, 14964, 14975, 14984, 14952, 14999, 14961, 14981, 14986,
    15086, 15057, 15059, 15080, 15093, 15055, 15049, 15077, 15090, 15109,
]}


def _episodes(release, simulator, population):
    ids = [i for group in population.values() for i in group]
    shards = sorted({i // EPISODES_PER_SHARD for i in ids})
    entries = {entry.ref.episode_id: entry for entry in episode_selection(release, shards)}
    factory = golden_simulator_factory(simulator)
    episodes = []
    for episode_id in ids:
        entry = entries[episode_id]
        heldout = episode_id in population["heldout_physics"]
        if ((entry.ref.cog_seed in HELD_OUT_COG_IDS) != heldout
                or (heldout and entry.ref.split != "validation")):
            raise ValueError(f"Episode {episode_id} has unexpected physics or split")
        episodes.append(load_golden_episode(release, factory, entry, allow_one_ulp_replay_angle=True))
    return episodes


def _rng(*seed):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed)))


def _pusher_errors(episode_id, ticks):
    """Position bias/jitter in pixels, with a filtered velocity derivative."""
    rng = _rng(23, episode_id)
    dt = 1 / CONTROL_HZ
    retention = np.exp(-dt / 0.2)
    bias, jitter = rng.normal(0, 0.5, size=(2, 2))
    velocity = np.zeros(2)
    errors = np.empty((ticks + 16, 4), dtype=np.float32)
    for row, change in zip(errors, rng.normal(0, 0.5 * np.sqrt(1 - retention**2), (len(errors), 2)), strict=True):
        following = retention * jitter + change
        velocity += 0.5 * ((following - jitter) / dt - velocity)
        jitter = following
        row[:2], row[2:] = bias + jitter, velocity
    return errors[16:]


class _Camera:
    """Processed sensor profile with shared calibration and per-episode noise streams."""

    def __init__(self, episodes):
        fixed = _rng(29, 0, 3)
        self.offset = fixed.normal(0, 0.35, (_SIZE, _SIZE, 3)).astype(np.float32)
        self.gain = fixed.normal(0, 0.0015, (_SIZE, _SIZE, 3)).astype(np.float32)
        self.streams = [tuple(_rng(29, ep.ref.episode_id, stream) for stream in (1, 2, 4)) for ep in episodes]
        self.row_offsets = [row.normal(0, 0.45, (_SIZE, 1, 1)).astype(np.float32) for _, _, row in self.streams]
        self.retention = float(np.exp(-1 / (CONTROL_HZ * 0.2)))
        self.innovation = 0.45 * np.sqrt(1 - self.retention**2)

    def read(self, image, lane):
        independent, shared, rows = self.streams[lane]
        halo = (_SIZE + 2, _SIZE + 2)
        white = np.sqrt(0.75) * independent.standard_normal((*halo, 3), dtype=np.float32)
        white += np.sqrt(0.25) * shared.standard_normal((*halo, 1), dtype=np.float32)
        horizontal = 0.1 * white[:, :-2] + 0.8 * white[:, 1:-1] + 0.1 * white[:, 2:]
        field = 0.1 * horizontal[:-2] + 0.8 * horizontal[1:-1] + 0.1 * horizontal[2:]
        field /= 0.1**2 + 0.8**2 + 0.1**2
        row = self.row_offsets[lane]
        row *= self.retention
        row += self.innovation * rows.standard_normal(row.shape, dtype=np.float32)
        values = image.astype(np.float32)
        values += values * self.gain + self.offset + row + np.sqrt(1.0 + (4.0 / 255) * values) * field
        return np.clip(np.rint(values), 0, 255).astype(np.uint8)


def _rollout(model, device, factory, episodes, *, broad, noisy, controls_only=False):
    """Keep lanes fixed through each cold start. Finished lanes are never reused."""
    simulators = [_GoldenSimulator(factory()) for _ in episodes]
    for sim in simulators:
        sim.env.render_size = _SIZE
    frames = [sim.reset(ep.reset) for sim, ep in zip(simulators, episodes, strict=True)]
    goals = np.zeros((_BATCH, 3), dtype=np.float32)
    for lane, ep in enumerate(episodes):
        if not np.array_equal(frames[lane].golden_state, ep.golden_states[0]):
            raise ValueError(f"Rendered initial state mismatch in episode {ep.ref.episode_id}")
        goals[lane] = ep.goal_pose
    goals = torch.as_tensor(goals, device=device)
    budgets = [(6 if broad else 3) * len(ep) for ep in episodes]
    if noisy:
        camera = _Camera(episodes)
        errors = [_pusher_errors(ep.ref.episode_id, budget + 1)
                  for ep, budget in zip(episodes, budgets, strict=True)]
    traces = [dict(states=[frame.golden_state], commands=[], outputs=[], coverage=[]) for frame in frames]
    held = np.zeros((_BATCH, 2), dtype=np.float32)
    rgb = np.zeros((_BATCH, _SIZE, _SIZE, 3), dtype=np.uint8)
    pusher = np.zeros((_BATCH, 4), dtype=np.float32)
    active = list(range(len(episodes)))
    carry = None
    for tick in range(max(budgets) + 1):
        for lane in active:
            frame = frames[lane]
            rgb[lane] = camera.read(frame.rgb, lane) if noisy else frame.rgb
            pusher[lane, :2], pusher[lane, 2:] = frame.pusher_xy, frame.state[5:7]
            if noisy:
                pusher[lane] += errors[lane][tick]
        features = telemetry(torch.as_tensor(pusher, device=device), torch.as_tensor(held, device=device),
                             torch.full((_BATCH, 1), tick > 0, device=device, dtype=torch.bool), goals)
        prediction, carry = model.step(torch.as_tensor(rgb, device=device), features, carry)
        outputs = prediction.float().cpu().numpy()
        if controls_only:
            outputs = outputs[:, [0, 1, 15]]  # Only XY and STOP have trained scalar readouts.
        if outputs.shape != (_BATCH, 3 if controls_only else 16) or not np.isfinite(outputs[active]).all():
            raise ValueError(f"Expected finite B16 joint predictions at tick {tick}")
        moving = []
        for lane in active:
            trace, ep = traces[lane], episodes[lane]
            trace["outputs"].append(outputs[lane].copy())
            # Consume the observed final state and allow STOP on the budget boundary.
            if tick and outputs[lane, -1] > 0 and trace["coverage"][-1] > _THRESHOLD:
                continue
            if tick == budgets[lane]:
                continue
            if tick == 0:
                command = (frames[lane].pusher_xy if broad else ep.commands[0]).copy()
            else:
                command = (np.clip(outputs[lane, :2], -1, 1) + 1) * 256
            frame = simulators[lane].step(command)
            if not np.isfinite(frame.golden_state).all():
                raise ValueError(f"Nonfinite simulator state in episode {ep.ref.episode_id}")
            if not broad and tick == 0 and not np.array_equal(frame.golden_state, ep.golden_states[1]):
                raise ValueError(f"Panel prefix differs from release in episode {ep.ref.episode_id}")
            frames[lane], held[lane] = frame, command
            trace["states"].append(frame.golden_state)
            trace["commands"].append(command)
            trace["coverage"].append(goal_coverage(frame.block_pose, ep.goal_pose))
            moving.append(lane)
        active = moving
        if not active:
            break
    return traces


def _score(ep, trace, multiplier, path):
    budget = len(ep) * multiplier
    coverage = trace["coverage"][:budget]
    moves = len(coverage)
    # Observation zero's forced first MOVE takes precedence over the decoder.
    stops = [{"commands": t, "measured_coverage": coverage[t - 1]}
             for t in range(1, moves + 1) if trace["outputs"][t][-1] > 0]
    accepted = bool(stops and stops[-1]["measured_coverage"] > _THRESHOLD)
    if accepted and stops[-1]["commands"] != moves or not accepted and moves != budget:
        raise RuntimeError("Unexpected dynamics after STOP or truncated trajectory")
    first_reach = next((t for t, value in enumerate(coverage, 1) if value > _THRESHOLD), None)
    first_stop = stops[0] if stops else None
    return {
        "episode_id": ep.ref.episode_id, "physics_id": ep.ref.cog_seed, "split": ep.ref.split,
        "reset_seed": ep.ref.reset_seed, "goal_pose": ep.goal_pose.tolist(),
        "golden_commands_count": len(ep), "planned_commands": budget, "commands": moves,
        "first_success_tick": first_reach, "ever_success": first_reach is not None,
        "terminal_success": coverage[-1] > _THRESHOLD, "best_goal_coverage": max(coverage),
        "terminal_goal_coverage": coverage[-1], "stop_success": accepted, "timed_out": not accepted,
        "stop_after_tick": moves if accepted else None, "stop_attempts": stops, "raw_first_stop": first_stop,
        "raw_successful_stop": bool(first_stop and first_stop["measured_coverage"] > _THRESHOLD),
        "raw_goal_success": first_reach is not None and (not first_stop or first_reach <= first_stop["commands"]),
        "trajectory": path,
    }


def _summary(rows):
    return {
        "episodes": len(rows),
        "goal_successes": sum(row["ever_success"] for row in rows),
        "reaches_by_budget": {
            f"{budget}x": sum(row["first_success_tick"] is not None
                              and row["first_success_tick"] <= budget * row["golden_commands_count"]
                              for row in rows)
            for budget in (1, 2, 3, 6)
            if budget * rows[0]["golden_commands_count"] <= rows[0]["planned_commands"]
        },
        "terminal_successes": sum(row["terminal_success"] for row in rows),
        "successful_stops": sum(row["stop_success"] for row in rows),
        "timeouts": sum(row["timed_out"] for row in rows),
        "raw_goal_successes": sum(row["raw_goal_success"] for row in rows),
        "raw_successful_stops": sum(row["raw_successful_stop"] for row in rows),
        "raw_timeouts": sum(not row["raw_first_stop"] for row in rows),
        "mean_commands": fmean(row["commands"] for row in rows),
        "mean_best_goal_coverage": fmean(row["best_goal_coverage"] for row in rows),
        "mean_terminal_goal_coverage": fmean(row["terminal_goal_coverage"] for row in rows),
    }


def _evaluate_arm(model, directory, step, checkpoint, release, factory, episodes, name,
                  population, supervision):
    controls_only = supervision != "kinematics"
    broad, noisy = name in ("clean", "processed_noise"), name == "processed_noise"
    directory.mkdir(parents=True, exist_ok=False)
    device = next(model.parameters()).device
    started = perf_counter()
    scores = {3: [], 6: []} if broad else {3: []}
    for offset in range(0, len(episodes), _BATCH):
        group = episodes[offset:offset + _BATCH]
        traces = _rollout(model, device, factory, group, broad=broad, noisy=noisy,
                          controls_only=controls_only)
        for ep, trace in zip(group, traces, strict=True):
            path = f"episode-{ep.ref.episode_id}.npz"
            np.savez_compressed(directory / path, **trace)
            for multiplier, rows in scores.items():
                rows.append(_score(ep, trace, multiplier, path))
        print(json.dumps(dict(evaluation=name, completed=len(scores[3]), total=len(episodes),
                              stops={k: sum(r["stop_success"] for r in v) for k, v in scores.items()})), flush=True)
    summaries = {}
    for multiplier, rows in scores.items():
        by_id = {row["episode_id"]: row for row in rows}
        summary = _summary(rows)
        report = {
            "schema": "pusht.hybrid_gru.evaluation.v1", "experimental": True,
            "completed_updates": step, "checkpoint": str(checkpoint) if checkpoint is not None else None,
            "supervision": supervision,
            "stored_outputs": "XY and STOP" if controls_only else "XY, successor state and STOP",
            "dataset_identity": release.data_identity, "dataset_manifest_sha256": release.manifest_sha256,
            "simulator_revision": RELEASE_REVISION, "controls_hz": CONTROL_HZ, "population": population,
            "move_budget_multiplier": multiplier, "first_move_source": "reset_pusher_position" if broad else "golden_first_command",
            "stop_gate": "positive STOP prediction and measured coverage strictly above 0.95",
            "rejected_stop_actuation": "jointly_decoded_setpoint",
            "image_noise_profile": "processed" if noisy else None, "image_noise_seed": 29 if noisy else None,
            "pusher_noise_seed": 23 if noisy else None, "summary": summary, "cases": rows,
            "population_summary": {key: _summary([by_id[i] for i in ids]) for key, ids in population.items()},
            "trajectory_layout": "One trace per episode. Read commands and coverage [:commands], states and "
                                 "normalized outputs [:commands+1]. Both budgets share the same prefix.",
            "wall_seconds_all_budgets": perf_counter() - started,
        }
        filename = "results.json" if multiplier == 3 else "extension-6x.json"
        (directory / filename).write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        summaries[f"{multiplier}x"] = summary
    return summaries


@torch.no_grad()
def evaluate(model, output, step, *, release_manifest, simulator, checkpoint=None,
             supervision="kinematics", full_cohort=False, panel=True, noisy=True):
    """Run a short diagnostic panel and/or the whole-task evaluation."""
    release = PushTRelease(Path(release_manifest))
    simulator = Path(simulator)
    factory = released_simulator_factory(simulator, RELEASE_REVISION, render=True)
    root = Path(output) / "evaluations" / f"step-{step:06d}"
    was_training = model.training
    model.eval()
    reports = {}
    try:
        if panel:
            name = "heldout5" if step == 256 else "fixed15"
            population = {"heldout_physics": PANEL["heldout_physics"]} if step == 256 else PANEL
            subset = _episodes(release, simulator, population)
            reports[name] = _evaluate_arm(model, root / name, step, checkpoint, release, factory,
                                          subset, name, population, supervision)
        if full_cohort:
            broad = _episodes(release, simulator, COHORT)
            for name in (("clean", "processed_noise") if noisy else ("clean",)):
                reports[name] = _evaluate_arm(model, root / name, step, checkpoint, release, factory,
                                              broad, name, COHORT, supervision)
        return reports
    finally:
        model.train(was_training)


def load_policy(config, checkpoint, *, step=None, device="cuda"):
    """Load raw model weights or a full training checkpoint with tensor-only deserialization."""
    from .engine import create_policy, supervision

    kind = supervision(config)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if "model" in state:
        if supervision(state["config"]) != kind:
            raise ValueError("Checkpoint has different supervision")
        if step is not None and step != state["step"]:
            raise ValueError("Requested step differs from checkpoint")
        step = state["step"]
        state = state["model"]
    else:
        from consequence.config import load_json_object

        metadata = Path(checkpoint).with_name("manifest.json")
        row = load_json_object(metadata).get(Path(checkpoint).name, {}) if metadata.is_file() else {}
        if row.get("supervision", kind) != kind:
            raise ValueError("Requested supervision differs from the weight manifest")
        if step is not None and step != row.get("step", step):
            raise ValueError("Requested step differs from the weight manifest")
        step = row.get("step", step)
        if type(step) is not int or step < 1:
            raise ValueError("Supply --step when loading raw weights without a manifest")
    policy = create_policy(kind)
    policy.load_state_dict(state)
    return policy.to(device).eval(), step


def main():
    from consequence.config import load_json_object

    parser = argparse.ArgumentParser(description="Score Push-T weights on all 150 clean and noisy starts.")
    parser.add_argument("config", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--step", type=int, help="Update number for a raw weight file")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--clean-only", action="store_true", help="Skip sensor-noise tests")
    mode.add_argument("--panel", action="store_true", help="Run the shorter expert-prefix diagnostic only")
    args = parser.parse_args()
    config = load_json_object(args.config)
    if not torch.cuda.is_available():
        parser.error("Rollouts require CUDA")
    policy, step = load_policy(config, args.checkpoint, step=args.step)
    policy.compile_components()
    reports = evaluate(policy, args.output, step, release_manifest=config["release_manifest"],
                       simulator=config["simulator"], checkpoint=args.checkpoint,
                       supervision=policy.supervision, panel=args.panel,
                       full_cohort=not args.panel, noisy=not args.clean_only)
    print(json.dumps(reports, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
