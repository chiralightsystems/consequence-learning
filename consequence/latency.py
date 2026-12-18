"""Time single-observation decisions while replaying the recorded commands."""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from .config import load_json_object
from .results import timing


def push_trials(args):
    from .pusht import evaluate as push
    from .pusht.data import telemetry

    config = load_json_object(args.config)
    report = args.traces / "extension-6x.json"
    run = load_json_object(report)
    if run["image_noise_profile"] is not None or run["pusher_noise_seed"] is not None:
        raise ValueError("Latency replay requires the clean evaluation")
    cases = run["cases"]
    model, _ = push.load_policy(config, args.checkpoint, step=run["completed_updates"])
    model.compile_components()
    simulator = Path(config["simulator"])
    episodes = push._episodes(push.PushTRelease(Path(config["release_manifest"])), simulator, push.COHORT)
    if run["supervision"] != config["supervision"] or [r["episode_id"] for r in cases] != [
            ep.ref.episode_id for ep in episodes]:
        raise ValueError("Use the matching clean 150-case evaluation")
    factory = push.released_simulator_factory(simulator, render=True)

    def trial(i):
        row, ep = cases[i], episodes[i]
        sim = push._GoldenSimulator(factory())
        sim.env.render_size = 112
        obs = sim.reset(ep.reset)
        with np.load(report.parent / row["trajectory"]) as trace:
            commands, states = trace["commands"], trace["states"]
        if len(commands) != row["commands"] or not np.array_equal(commands[0], obs.pusher_xy):
            raise ValueError("Expected a forced initial hold")
        carry, elapsed = None, []
        torch.cuda.synchronize()
        start = perf_counter_ns()
        goal = torch.from_numpy(ep.goal_pose).cuda()[None]
        previous = np.zeros(2, np.float32)
        torch.cuda.synchronize()
        setup = perf_counter_ns() - start
        for t in range(len(commands)+1):
            if not np.array_equal(obs.golden_state, states[t]):
                raise ValueError(f"Push-T replay drift at {i}, {t}")
            start = perf_counter_ns()
            image = torch.from_numpy(obs.rgb).cuda()[None]
            sensors = torch.from_numpy(obs.golden_state[6:10]).cuda()[None]
            features = telemetry(sensors, torch.from_numpy(previous).cuda()[None],
                                 torch.tensor([[t > 0]], device="cuda"), goal)
            out, carry = model.step(image, features, carry)
            scalar = out[0].cpu().numpy()
            stop = scalar[-1].item()
            action = (np.clip(scalar[:2], -1, 1) + 1) * 256
            elapsed.append(perf_counter_ns() - start)
            if not np.isfinite(action).all() or not np.isfinite(stop):
                raise FloatingPointError("Non-finite Push-T response")
            if t < len(commands):
                previous = commands[t]
                obs = sim.step(previous)
        return dict(case=row["episode_id"], setup_ns=setup, hold_ns=elapsed[0],
                    actions_ns=elapsed[1:-1], terminal_ns=elapsed[-1])

    return len(cases), trial


def cube_trials(args, environment):
    from .cube.evaluate import SEED
    from .cube.model import from_checkpoint

    report = args.traces / "results.json"
    if load_json_object(report)["cases"] != 50:
        raise ValueError("Expected the Cube-Single 50-case evaluation")
    model = from_checkpoint(args.checkpoint).cuda()
    model.compile_components()

    def trial(i):
        obs = environment.reset_case(i, SEED + i)
        with np.load(report.parent / f"case-{i:03d}.npz") as trace:
            commands, distances, scores = trace["command"], trace["goal_distance"], trace["stop_score"]
        carry, elapsed = None, []
        torch.cuda.synchronize()
        start = perf_counter_ns()
        previous = np.zeros(5, np.float32)
        goal = model.encode(torch.from_numpy(obs["goal_rgb"]).cuda()[None])
        torch.cuda.synchronize()
        setup = perf_counter_ns() - start
        for t, score in enumerate(scores):
            if abs(obs["goal_distance"] - distances[t]) > 1e-7:
                raise ValueError(f"Cube replay drift at {i}, {t}")
            start = perf_counter_ns()
            result, carry = model.online_step(
                torch.from_numpy(obs["rgb"]).cuda()[None],
                torch.from_numpy(obs["proprio"]).cuda()[None],
                torch.from_numpy(previous).cuda()[None],
                torch.tensor([[t > 0]], device="cuda"), goal, carry)
            stop = result["stop"].item()
            action = result["command"][0].cpu().numpy() if t < len(commands) else None
            elapsed.append(perf_counter_ns() - start)
            if not np.isfinite(stop) or abs(score-stop) > 1e-5:
                raise ValueError(f"Cube STOP drift at {i}, {t}")
            if action is not None:
                if not np.allclose(action, commands[t], rtol=0, atol=1e-5):
                    raise ValueError(f"Cube command drift at {i}, {t}")
                previous = commands[t]
                obs = environment.step(previous)
        if len(elapsed) != len(commands) + int(obs["success"]):
            raise ValueError("Unexpected terminal probe")
        return dict(case=i, setup_ns=setup, hold_ns=0, actions_ns=elapsed[:len(commands)],
                    terminal_ns=elapsed[-1] if obs["success"] else 0)

    return 50, trial


def measure(destination, count, trial):
    warm = 0
    for case in range(count):
        warm += len(trial(case)["actions_ns"])
        if warm >= 100:
            break
    rows = [trial(case) for case in range(count)]
    with destination.open("x", encoding="utf-8") as stream:
        json.dump({"device": torch.cuda.get_device_name(), "trials": rows}, stream, allow_nan=False)
        stream.write("\n")
    n, mean, p50, p95 = timing(rows)
    print(f"{n} decisions, mean {mean:.2f} ms, median {p50:.2f} ms, p95 {p95:.2f} ms")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("pusht", "cube"))
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("traces", type=Path, help="Clean evaluation directory containing the per-trial files")
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, help="Push-T training configuration")
    parser.add_argument("--python", default=".venv-cube/bin/python")
    parser.add_argument("--checkout", type=Path, default=Path("data/H-JEPA"))
    parser.add_argument("--cohort", type=Path, default=Path("data/cube-test/cohort.json"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Select a new output path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.task == "pusht":
        if args.config is None:
            parser.error("Supply the Push-T configuration with --config")
        measure(args.output, *push_trials(args))
    else:
        from .cube.client import Simulator
        with Simulator(args.python, args.checkout, args.cohort) as environment:
            measure(args.output, *cube_trials(args, environment))


if __name__ == "__main__":
    main()
