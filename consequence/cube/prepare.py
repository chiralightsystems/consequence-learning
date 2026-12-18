"""Bind the released fifty Cube tasks or collect fresh matched expert episodes.

The scripted expert sees simulator state only while producing demonstrations.
The policy corpus exposes measured RGB, self-telemetry and normalized commands.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import time

import numpy as np

from consequence.cube.common import REVISION, TASK_REVISION, TASK_SHA256, identity, write_json, cpu_environment
from consequence.cube.data import normalization
from consequence.cube.simulator import VisualCube

_SIMULATOR = None
EXPERT_CONFIGURATION = {"segment_dt": 0.4, "noise": 0.1, "noise_smoothing": 0.5}


def convert_cohort(asset, output):
    cpu_environment()
    import torch
    if identity(asset)["sha256"] != TASK_SHA256:
        raise ValueError("Use the original H-JEPA Cube task asset")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    # The official asset contains NumPy objects. Load only after hashing.
    payload = torch.load(asset, weights_only=False, map_location="cpu")
    if len(payload["data"]) != 50 or payload["goal_offset_steps"] != 20:
        raise ValueError("Expected the released fifty grasp-centered Cube tasks")
    tasks = []
    for index, episode in enumerate(payload["data"]):
        value = lambda key: np.asarray(episode[key])
        rgb = value("pixels").transpose(0, 2, 3, 1)
        name = f"case-{index:02d}.npz"
        np.savez_compressed(output / name,
                            qpos=value("qpos")[0], qvel=value("qvel")[0],
                            goal_pos=value("privileged_block_0_pos")[-1],
                            goal_quat=value("privileged_block_0_quat")[-1],
                            goal_rgb=rgb[-1])
        tasks.append({"index": index, "path": name,
                      "source_validation_episode": int(payload["episodes_idx"][index]),
                      "source_global_episode": 9800 + int(payload["episodes_idx"][index]),
                      "source_start_step": int(payload["start_steps"][index])})
    result = {"format": "visual_cube_cohort_v1",
              "source_revision": REVISION, "asset_revision": TASK_REVISION,
              "asset_sha256": TASK_SHA256, "episodes": tasks,
              "command_budget": 30, "asset_generation_budget": int(payload["eval_budget"]),
              "success": "Euclidean cube XYZ distance <=0.04m; orientation and gripper position do not enter",
              "goal_selection": "unchanged evaluator: first actual state and final actual state of each 20-row chunk",
              "goal_offset_metadata": 20, "measured_boundary_count": 20,
              "environment_steps_between_boundaries": 19,
              "excluded_source_population": "all original validation episodes 9800..9999"}
    write_json(output / "cohort.json", result)
    return result


def _init_collector(checkout):
    global _SIMULATOR
    cpu_environment()
    _SIMULATOR = VisualCube(checkout, collection=True)


def _collect_one(arguments):
    seed, output = arguments
    simulator = _SIMULATOR
    from ogbench.manipspace.oracles.plan.cube_plan import CubePlanOracle
    ob, info = simulator.reset(seed)
    oracle = CubePlanOracle(simulator.env, **EXPERT_CONFIGURATION)
    oracle.reset(ob, info)
    infos, snapshots, commands = [info], [simulator.snapshot()], []
    for _ in range(105):
        command = np.asarray(oracle.select_action(ob, info), dtype=np.float32)
        command = np.clip(command, -1, 1)
        ob, _, _, _, info = simulator.env.step(command)
        simulator.steps += 1
        commands.append(command)
        infos.append(info)
        snapshots.append(simulator.snapshot())
        if oracle.done:
            break
    z = np.asarray([item["privileged/block_0_pos"][2] for item in infos])
    lifted = np.flatnonzero(z >= z[0] + 0.02)
    if len(lifted) == 0:
        return {"seed": seed, "accepted": False, "reason": "no lift"}
    lift = int(lifted[0])
    contact = np.asarray([item["proprio/gripper_contact"][0] >= 0.5 for item in infos])
    prior = np.flatnonzero(contact[:lift + 1])
    if len(prior) == 0:
        return {"seed": seed, "accepted": False, "reason": "no grasp contact"}
    grasp = lift if contact[lift] else int(prior[-1])
    while grasp > 0 and contact[grasp - 1]:
        grasp -= 1
    start, end = grasp - 10, grasp + 10
    if start < 0 or end > len(infos):
        return {"seed": seed, "accepted": False, "reason": "insufficient matched context"}
    selected = infos[start:end]
    goal_pos = np.asarray(selected[-1]["privileged/block_0_pos"])
    initial_distance = float(np.linalg.norm(selected[0]["privileged/block_0_pos"] - goal_pos))
    if initial_distance <= 0.04:
        return {"seed": seed, "accepted": False, "reason": "already within success radius"}
    from consequence.cube.simulator import telemetry
    rgb = []
    for snapshot in snapshots[start:end]:
        simulator.restore(snapshot)
        rgb.append(np.asarray(simulator.base.render()).copy())
    rgb = np.stack(rgb)
    # Exact replay proof uses the full MuJoCo integration state, not only qpos/qvel.
    simulator.restore(snapshots[start])
    simulator.env.step(commands[start])
    replay_error = float(np.max(np.abs(simulator.base.data.qpos - selected[1]["qpos"])))
    if replay_error > 1e-10:
        raise RuntimeError(f"Integration-state replay failed: {replay_error}")
    name = f"episode-{seed:08d}.npz"
    np.savez_compressed(Path(output) / name, rgb=rgb,
                        proprio=np.stack([telemetry(item) for item in selected]),
                        command=np.asarray(commands[start:end - 1], np.float32), goal_rgb=rgb[-1])
    return {"seed": seed, "accepted": True, "path": name, "length": len(rgb),
            "source_start_step": start, "grasp_step": grasp, "first_lift_step": lift,
            "initial_goal_distance_m": initial_distance, "replay_qpos_max_abs": replay_error}


def collect(checkout, output, count, workers, first_seed):
    # Set before spawning so NumPy imports in new workers inherit bounded BLAS
    # threads and every simulator child starts with CUDA hidden.
    cpu_environment()
    started = time.monotonic()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    accepted, rejected = [], []
    # Extra candidates accommodate rare failed noisy grasps without duplicating demonstrations.
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_init_collector, initargs=(checkout,)) as pool:
        seed = first_seed
        while len(accepted) < count:
            remaining = count - len(accepted)
            batch = range(seed, seed + min(remaining, 64))
            for result in pool.map(_collect_one, [(value, str(output)) for value in batch]):
                (accepted if result["accepted"] else rejected).append(result)
            seed = batch.stop
            print(f"accepted={len(accepted)}/{count} rejected={len(rejected)} seconds={time.monotonic()-started:.1f}", flush=True)
    proprio_episodes = []
    for item in accepted:
        with np.load(output / item["path"], allow_pickle=False) as archive:
            proprio_episodes.append({"proprio": archive["proprio"]})
    result = {"format": "visual_cube_corpus_v1",
              "source_revision": REVISION,
              "episodes": accepted, "rejections": rejected,
              "normalization": normalization(proprio_episodes),
              "elapsed_seconds": time.monotonic() - started,
              "population": "fresh scripted expert, independent seeds; no released train or validation episodes",
              "task_sampling": "official grasp-centered: first 2cm lift, contiguous contact>=0.5 onset, start=grasp-10, twenty measured boundaries",
              "supervision": "19 applied five-coordinate commands and measured successors, then terminal STOP; goal is actual final RGB",
              "ingress": "RGB, robot selftelemetry, previous command/valid, goal RGB; cube poses are diagnostic only"}
    write_json(output / "corpus.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    cohort = sub.add_parser("cohort")
    cohort.add_argument("--asset", required=True)
    cohort.add_argument("--output", required=True)
    training = sub.add_parser("collect")
    training.add_argument("--checkout", required=True)
    training.add_argument("--output", required=True)
    training.add_argument("--count", type=int, default=1024)
    training.add_argument("--workers", type=int, default=4)
    training.add_argument("--first-seed", type=int, default=200000)
    args = parser.parse_args()
    if args.operation == "collect" and min(args.count, args.workers) < 1:
        parser.error("count and workers must be positive")
    if args.operation == "cohort":
        result = convert_cohort(args.asset, args.output)
    else:
        result = collect(args.checkout, args.output, args.count, args.workers,
                         args.first_seed)
    print({"episodes": len(result["episodes"]), "output": args.output}, flush=True)


if __name__ == "__main__":
    main()
