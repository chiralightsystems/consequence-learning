"""Disposable maximum-scheduled-batch memory check, with full optimizer state."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    from consequence.config import load_json_object
    import torch
    from .engine import prepare, update

    config = load_json_object(args.config)
    args.output.mkdir(parents=True, exist_ok=False)
    model, opts, data = prepare(config)
    info = dict(gpu=torch.cuda.get_device_name(), capacity=torch.cuda.mem_get_info()[1],
                parameters=sum(p.numel() for p in model.parameters()),
                stack_parameters=sum(p.numel() for p in model.core.parameters()),
                largest_step=data.largest_step, max_frames=max(data.frame_counts),
                fit_only=True, supervision=model.supervision, torch=torch.__version__, records=[])
    print(json.dumps(info), flush=True)
    torch.cuda.reset_peak_memory_stats()
    for number in range(1, 3):
        # Replay afresh on each pass. The second pass includes persistent optimizer state.
        batch = data.batch(data.largest_step)
        row = update(model, opts, batch, number)
        info["records"].append(row)
        print(json.dumps(row), flush=True)
        if row["free_bytes"] < 512 * 2**20:
            raise MemoryError("Less than 512 MiB of free device memory")
        del batch
    if any(p.grad is None for p in model.parameters()):
        raise RuntimeError("Training failed to reach a parameter")
    if model.supervision == "command_stop_only":
        grad = model.decoder.head.weight.grad
        if grad[2:15].count_nonzero() or not grad[:2].count_nonzero() or not grad[15].count_nonzero():
            raise RuntimeError("Expected gradients on XY and STOP only")
    model.eval()
    with torch.inference_mode():
        carry = None
        for _ in range(2):
            y, carry = model.step(torch.zeros(16,112,112,3, dtype=torch.uint8, device="cuda"),
                                  torch.zeros(16,11, device="cuda"), carry)
            if not y.isfinite().all():
                raise FloatingPointError("Nonfinite online output")
    info.update(passed=True, peak_reserved=torch.cuda.max_memory_reserved(),
                peak_allocated=torch.cuda.max_memory_allocated())
    (args.output / "result.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
