"""Train the Cube-Single policy for 256 updates on 1,024 scripted demonstrations."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from consequence.optim import build_optimizers
from consequence.cube.common import identity, write_json
from consequence.cube.model import CubePolicy
from consequence.cube.data import TrainingCorpus

HORIZON = 256
RECIPE = {"model_seed": 42, "data_seed": 17042, "batch_size": 16, "lr": 2e-4}


def batch_for(corpus, recipe, step):
    rng = np.random.default_rng(np.random.SeedSequence([recipe["data_seed"], step]))
    indices = rng.choice(len(corpus), size=recipe["batch_size"], replace=False).tolist()
    packed = corpus.collate(indices)
    return indices, {k: torch.from_numpy(v).to("cuda") if isinstance(v, np.ndarray) else v
                     for k, v in packed.items()}


def update(model, optimizers, batch):
    for opt in optimizers.values():
        opt.zero_grad(set_to_none=True)
    losses = model.losses(batch)
    if not torch.stack(list(losses.values())).isfinite().all():
        raise FloatingPointError("Nonfinite Cube loss")
    losses["total"].backward()
    norms = {}
    for label, module in (("vision", model.vision), ("hybrid", model.core), ("decoder", model.image)):
        norm = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in module.parameters()]))
        if not torch.isfinite(norm) or norm <= 0:
            raise FloatingPointError(f"Missing or nonfinite {label} credit")
        norms[label] = norm.item()
    total = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    for opt in optimizers.values():
        opt.step()
    torch.cuda.synchronize()
    return dict(losses={k: v.item() for k, v in losses.items()}, gradient_norm=total.item(),
                component_gradients=norms, peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved(), free_bytes=torch.cuda.mem_get_info()[0])


def save(model, optimizers, config, output, step):
    latest = output / "rolling.pt"
    partial = latest.with_suffix(".partial")
    torch.save(dict(step=step, model=model.state_dict(), config=config,
                    optimizers={k: v.state_dict() for k, v in optimizers.items()},
                    cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()), partial)
    partial.replace(latest)
    if step == HORIZON:
        latest = latest.replace(output / f"step-{step:06d}.pt")
    print(f"Saved step {step} to {latest}", flush=True)
    return latest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path, help="Intermediate rolling checkpoint")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires CUDA")
    corpus = TrainingCorpus(args.corpus)
    if corpus.lengths != (20,) * 1024:
        raise ValueError("Expected 1,024 complete grasp-centered demonstrations")
    config = {"training": RECIPE, "corpus_sha256": identity(corpus.root / "corpus.json")["sha256"]}
    torch.manual_seed(RECIPE["model_seed"])
    model = CubePolicy(corpus.normalization["proprio_mean"], corpus.normalization["proprio_scale"]).cuda()
    model.compile_components()
    optimizers = build_optimizers(model)
    for opt in optimizers.values():
        for group in opt.param_groups:
            group["lr"] = RECIPE["lr"]
    start_step = 0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if state["config"] != config or not 0 < state["step"] < HORIZON:
            raise ValueError("Expected a matching intermediate checkpoint")
        start_step = state["step"]
        model.load_state_dict(state["model"])
        for name, opt in optimizers.items():
            opt.load_state_dict(state["optimizers"][name])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        del state
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "run.json", {**config, "start": start_step, "updates": HORIZON,
                                    "gpu": torch.cuda.get_device_name(), "torch": torch.__version__})
    recipe = RECIPE
    model.train()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    with (output / "metrics.ndjson").open("x", buffering=1) as log:
        for step in range(start_step + 1, HORIZON + 1):
            begin = perf_counter()
            indices, batch = batch_for(corpus, recipe, step)
            torch.manual_seed(recipe["model_seed"] + step)
            metrics = update(model, optimizers, batch)
            del batch
            row = dict(step=step, indices=indices, seconds=perf_counter()-begin,
                       elapsed=perf_counter()-start, **metrics)
            line = json.dumps(row, allow_nan=False)
            print(line, file=log)
            if step <= 3 or step % 16 == 0:
                print(line, flush=True)
            if step % 64 == 0 or step == HORIZON:
                destination = save(model, optimizers, config, output, step)
    write_json(output / "training.json", dict(updates=HORIZON, seconds=perf_counter()-start,
                      checkpoint=destination.name, peak_reserved=torch.cuda.max_memory_reserved()))


if __name__ == "__main__":
    main()
