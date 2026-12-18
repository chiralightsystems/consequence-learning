"""Measure Cube-Single success and first-STOP quality on 50 image-goal trials."""

import argparse
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from consequence.cube.client import Simulator
from consequence.cube.common import TASK_SHA256, load_json, write_json


SEED = 19000


def rollout_episode(environment, initial, budget, predict):
    """Measured Cube goal completion ends actuation; STOP quality is separate."""
    if type(budget) is not int or budget < 1:
        raise ValueError("Expected a positive physical command budget")
    observation, previous, valid = initial, np.zeros(5, np.float32), False
    commands, distances, seconds = [], [float(initial["goal_distance"])], []
    scores, stop_boundaries, first_stop, early = [], [], None, 0
    terminal_stop = None
    while True:
        terminal = bool(observation["success"])
        if not terminal and (observation["terminated"] or observation["truncated"] or len(commands) >= budget):
            break
        decision = predict(observation, previous, valid, terminal)
        score, elapsed = float(decision["stop_score"]), float(decision["policy_seconds"])
        if not math.isfinite(score) or not math.isfinite(elapsed) or elapsed < 0:
            raise FloatingPointError("Invalid Cube STOP score or policy timing")
        stop = score > 0
        scores.append(score)
        stop_boundaries.append(len(commands))
        if stop and first_stop is None:
            first_stop = {"boundary": len(commands), "score": score, "at_goal": terminal,
                          "goal_distance": float(observation["goal_distance"])}
        if terminal:
            terminal_stop = stop
            break  # A terminal decoder command is never inspected or applied.
        early += int(stop)
        command = np.asarray(decision["command"], dtype=np.float32)
        if command.shape != (5,) or not np.isfinite(command).all() or np.any(np.abs(command) > 1):
            raise FloatingPointError("Invalid Cube command")
        observation = environment.step(command)
        commands.append(command.copy())
        distances.append(float(observation["goal_distance"]))
        seconds.append(elapsed)
        previous, valid = command.copy(), True
    success = bool(observation["success"])
    row = {"success": success, "goal_reached": success, "commands": len(commands),
           "initial_goal_distance": distances[0], "final_goal_distance": distances[-1], "best_goal_distance": min(distances),
           "timeout": len(commands) == budget and not success,
           "terminated": bool(observation["terminated"]), "truncated": bool(observation["truncated"]),
           "mean_policy_seconds": float(np.mean(seconds)) if seconds else None,
           "stop_threshold": 0., "stop_requests": sum(score > 0 for score in scores), "early_stop_requests": early,
           "first_stop_boundary": first_stop["boundary"] if first_stop else None,
           "first_stop_goal_distance": first_stop["goal_distance"] if first_stop else None,
           "ungated_first_stop_success": bool(first_stop and first_stop["at_goal"]),
           "terminal_stop_requested": terminal_stop, "goal_reached_without_stop": success and terminal_stop is False,
           "terminal_probe_without_actuation": terminal_stop is not None}
    arrays = {"command": np.asarray(commands, np.float32).reshape(-1, 5), "goal_distance": np.asarray(distances),
              "inference_seconds": np.asarray(seconds), "stop_score": np.asarray(scores, np.float32),
              "stop_boundary": np.asarray(stop_boundaries, np.int32)}
    return row, arrays


def _rollout(model, environment, initial, budget):
    import torch
    device = model.proprio_mean.device
    goal = model.encode(torch.from_numpy(initial["goal_rgb"]).to(device)[None])
    carry = None

    def predict(observation, previous, valid, terminal):
        nonlocal carry
        start = perf_counter()
        prediction, carry = model.online_step(
            torch.from_numpy(observation["rgb"]).to(device)[None],
            torch.from_numpy(observation["proprio"]).to(device)[None],
            torch.from_numpy(previous).to(device)[None],
            torch.tensor([[valid]], device=device, dtype=torch.bool), goal, carry)
        return {"stop_score": prediction["stop"].item(),
                "command": None if terminal else prediction["command"][0].cpu().numpy(),
                "policy_seconds": perf_counter() - start}

    return rollout_episode(environment, initial, budget, predict)


def main():
    import torch
    from consequence.cube.model import from_checkpoint

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--python", default=sys.executable, help="Python for the CPU simulator")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cohort = args.cohort / "cohort.json" if args.cohort.is_dir() else args.cohort
    manifest = load_json(cohort)
    if (manifest["asset_sha256"] != TASK_SHA256 or len(manifest["episodes"]) != 50
            or manifest["command_budget"] != 30):
        raise ValueError("Expected the released Cube-Single test set")
    model = from_checkpoint(args.checkpoint).cuda()
    model.compile_components()
    directory = args.output
    directory.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    rows = []
    with torch.no_grad(), Simulator(args.python, args.checkout, cohort) as env:
        for case in range(50):
            initial = env.reset_case(case, SEED + case)
            row, arrays = _rollout(model, env, initial, 30)
            row["case"] = case
            np.savez_compressed(directory / f"case-{case:03d}.npz", **arrays)
            rows.append(row)
            print(f"Case {case}: success={row['success']}, commands={row['commands']}", flush=True)
    successes = sum(row["success"] for row in rows)
    result = {"cases": 50, "budget": 30, "seed": SEED, "successes": successes,
              "success_rate": successes / len(rows),
              "ungated_first_stop_successes": sum(r["ungated_first_stop_success"] for r in rows),
              "terminal_stop_requests": sum(r["terminal_stop_requested"] is True for r in rows),
              "mean_commands": sum(r["commands"] for r in rows) / len(rows),
              "wall_seconds": perf_counter() - started}
    write_json(directory / "results.json", {**result, "results": rows})
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
