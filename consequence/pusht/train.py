"""Cold or resumed training with bounded replay, full-episode gradients and staged scoring."""
from __future__ import annotations

import argparse
from contextlib import closing
from importlib.metadata import version
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import perf_counter, time


def milestones(image):
    control = (256, 2048, 4096, 5120)
    return control + (6144, 7168, 8192) if image else control


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def save(output, step, model, opts, config, *, milestone):
    import torch

    root = output / "checkpoints"
    root.mkdir(exist_ok=True)
    destination = root / (f"step-{step:06d}.pt" if milestone else "rolling.pt")
    tmp = destination.with_suffix(".partial")
    torch.save(dict(step=step, model=model.state_dict(), config=config,
                    optimizers={name: opt.state_dict() for name, opt in opts.items()},
                    cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()), tmp)
    tmp.replace(destination)
    if milestone:
        (root / "rolling.pt").unlink(missing_ok=True)
    write_json(output / "latest.json", dict(step=step, checkpoint=str(destination)))
    return destination


def restore(path, model, opts, config):
    import torch
    from .engine import supervision

    state = torch.load(path, weights_only=True, map_location="cpu")
    if supervision(state["config"]) != supervision(config):
        raise ValueError("Resume must preserve supervision")
    if any(state["config"][k] != config[k] for k in ("reference", "release_manifest", "simulator")):
        raise ValueError("Resume must preserve data schedule and simulator")
    model.load_state_dict(state["model"])
    for name, opt in opts.items():
        opt.load_state_dict(state["optimizers"][name])
    torch.set_rng_state(state["cpu_rng"])
    torch.cuda.set_rng_state(state["cuda_rng"])
    return state["step"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--until", type=int, help="Stop after this absolute update, saving a checkpoint")
    parser.add_argument("--no-eval", action="store_true", help="Skip all scheduled rollouts")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--fit-output", type=Path,
                        help="Require the disposable GPU fit test to pass in a separate process")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output directory")
    if args.fit_output:
        subprocess.run([sys.executable, "-B", "-u", "-m", __package__ + ".fit",
                        args.config, args.fit_output], check=True)
    from consequence.config import load_json_object
    from .release import PushTRelease
    from .simulator import RELEASE_REVISION
    import torch
    from .engine import supervision, lr_schedule, prepare, update
    from .evaluate import evaluate

    output = args.output
    config = load_json_object(args.config)
    kind = supervision(config)
    image = kind == "next_frame"
    endpoints = milestones(image)
    final = args.until if args.until is not None else endpoints[-1]
    if not 1 <= final <= endpoints[-1]:
        parser.error(f"--until must be in 1..{endpoints[-1]}")
    panel_steps = endpoints[1:]
    broad_steps = (5120,) if kind == "kinematics" else endpoints[2:]
    started = perf_counter()
    output.mkdir(exist_ok=False, parents=True)
    stop_requested = False

    def request_stop(*_):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    model, opts, data = prepare(config)
    release = PushTRelease(Path(config["release_manifest"]))
    step = restore(args.resume, model, opts, config) if args.resume else 0
    if step >= final:
        parser.error(f"Training already reached step {step}, choose a later --until")
    metadata = dict(config=config, final_update=final, evaluate=not args.no_eval,
                    resume=str(args.resume) if args.resume else None, starting_updates=step,
                    gpu=torch.cuda.get_device_name(), pid=os.getpid(), started_at=time(),
                    versions={k: version(k) for k in ("torch", "torchvision", "fla-core",
                                                        "flash-linear-attention", "triton", "numpy", "pymunk")},
                    dataset=release.data_identity, manifest_sha256=release.manifest_sha256,
                    simulator_revision=RELEASE_REVISION,
                    model_seed=17, data_seed=23, demos=len(data.entries), episodes_per_update=16,
                    frame_cache=False, prefetch_batches=1, full_bptt=True, vision_chunk=64,
                    compilation=["vision", "encoder", "stack", "decoder"],
                    parameters=sum(p.numel() for p in model.parameters()),
                    stack_parameters=sum(p.numel() for p in model.core.parameters()),
                    lr_schedule=lr_schedule(image),
                    checkpoints=endpoints, rolling_every=512, gradient_clip=1.,
                    optimizer_groups={name: [{k:v for k,v in group.items() if k != "params"}
                                            for group in opt.param_groups] for name,opt in opts.items()},
                    panel_updates=panel_steps, broad_updates=broad_steps, planned_frames=sum(data.frame_counts))
    if kind != "kinematics":
        metadata.update(heldout5_updates=[256], image_loss_weight=float(image),
                        kinematic_loss_weight=0., control_denominator=15,
                        unsupervised_diagnostics=["pusher_mse", "block_mse"])
    if image:
        metadata.update(image_chunk=16, margin_native_px=32)
    write_json(output / "run.json", metadata)
    print(json.dumps({"state": "training", "start": step, "planned": final, "pid": os.getpid()}))
    evaluations = {}
    torch.cuda.reset_peak_memory_stats()
    with (output / "metrics.ndjson").open("x", buffering=1) as metrics:
        with closing(data.batches(step + 1, final)) as batches:
            for batch in batches:
                step += 1
                row = update(model, opts, batch, step)
                del batch
                row["wall_seconds"] = perf_counter() - started
                row["timestamp"] = time()
                line = json.dumps(row, allow_nan=False)
                print(line, file=metrics)
                if step <= 5 or step % 16 == 0:
                    print(line)
                if step == final or step in endpoints or step % 512 == 0 or stop_requested:
                    saved = save(output, step, model, opts, config, milestone=step in endpoints)
                    print(json.dumps({"checkpoint": str(saved), "step": step}))
                if stop_requested:
                    break
                if not args.no_eval and (step in panel_steps or (kind != "kinematics" and step == 256)):
                    evaluations[step] = evaluate(model, output, step, checkpoint=saved,
                                                 release_manifest=config["release_manifest"],
                                                 supervision=kind, full_cohort=step in broad_steps,
                                                 simulator=config["simulator"])
                    write_json(output / "evaluation.json", evaluations)
                    if stop_requested:
                        break
    result = dict(completed_updates=step, manual_stop=stop_requested, evaluations=evaluations,
                  wall_seconds=perf_counter()-started, peak_reserved=torch.cuda.max_memory_reserved(),
                  peak_allocated=torch.cuda.max_memory_allocated())
    write_json(output / "results.json", result)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
