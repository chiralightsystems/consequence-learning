# Push-T with a hidden center of mass

Follow [the data guide](pusht-data.md) to prepare the simulator and data.
Run commands below from the project root in the PyTorch CUDA environment.
Use `CUDA_VISIBLE_DEVICES` to select one GPU. For headless runs set
`SDL_VIDEODRIVER=dummy` and `SDL_AUDIODRIVER=dummy`.

## Score a model

[Download the released weights](../weights/README.md#download-and-verify) before running the RGB example.

```bash
python -m consequence.verify_weights
python -m consequence.pusht.evaluate configs/pusht-rgb.json weights/pusht-rgb.pt runs/eval-rgb
```

Use the matching config and weights for each comparison.

| Config in `configs/` | File in `weights/` | Training targets | Updates |
|---|---|---|---:|
| pusht-command.json | pusht-command.pt | XY + STOP | 5,120 |
| pusht-kinematics.json | pusht-kinematics.pt | XY + STOP + kinematics | 5,120 |
| pusht-rgb.json | pusht-rgb-5120.pt | XY + STOP + next frame | 5,120 |
| pusht-rgb.json | pusht-rgb.pt | XY + STOP + next frame | 8,192 |

The evaluator accepts a model state dictionary or a full training checkpoint.
For raw weights without an accompanying manifest, pass `--step N`.
Each run needs a fresh evaluation directory. Use `--clean-only` to skip
sensor noise. The optional `--panel` diagnostic runs a different set with
the first expert command and a 3× budget, five starts at update 256 and
15 otherwise.

### Whole-task protocol

The default test uses ten starts per held-out center of mass, 150 starts
in total. It runs both clean and processed-noise input conditions with
16 fixed lanes. Each trial starts with empty state and a single command
holding the pusher at its starting position. Each subsequent decision uses
one fresh image and sensor reading. The evaluator counts a reach the
first time the block covers **more than 95%** of the goal. Only the
evaluator sees coverage.

A positive STOP ends the trial only above threshold. An early request
executes the XY command from the same prediction. The evaluator records
first requests separately, including requests below threshold, and checks
STOP again after the last allowed command. Budget limits are multiples
of the original demonstration length, including the hold.

Under `evaluations/step-NNNNNN/{clean,processed_noise}/`, inspect
`extension-6x.json` for cumulative reaches at 1×, 2×, 3× and 6×, STOP
statistics and per-case records. The 3× report in `results.json` scores
the same trajectories up to that earlier deadline. Each compressed
NumPy trace contains simulator states, executed commands, model outputs
and coverage.

## Train from scratch

```bash
python -m consequence.pusht.train configs/pusht-rgb.json runs/rgb --fit-output runs/fit-rgb
```

Replace the config to train another treatment. The optional `--fit-output`
runs two disposable updates on the largest scheduled batch and two online
decisions before starting fresh. The standalone command is
`python -m consequence.pusht.fit configs/pusht-rgb.json runs/fit-only`.
Use `--until 256` to stop training at a chosen update or `--no-eval` to skip
scheduled evaluations.

Training writes `metrics.ndjson`, `latest.json` and checkpoint files in the
output directory. It rotates `checkpoints/rolling.pt` every 512 updates
and saves separate files at 256, 2,048, 4,096 and 5,120. The RGB run also
saves 6,144, 7,168 and 8,192. Resume in a fresh directory from a full
checkpoint, including optimizer and random generator state.

```bash
python -m consequence.pusht.train configs/pusht-rgb.json runs/continued \
  --resume runs/rgb/checkpoints/step-005120.pt
```

Each update uses 16 complete demonstrations with full-episode gradients.
Replay workers prefetch one batch. Activation checkpointing uses chunks of
64 frames for the encoder and 16 predictions for the image loss. All
three treatments initialize from seed 17. The [model](../consequence/pusht/model.py)
preserves the CPU draw order of the matched experiments, including random
draws consumed by discarded layers. The RGB branch is initialized last.
The [optimizer schedule](../consequence/pusht/engine.py) uses the same
learning rates through 5,120 updates.

## Policy interface

Supply one RGB frame per tick as uint8 NHWC, 112 × 112. Build the 11 scalar
inputs using [telemetry](../consequence/pusht/data.py) from pusher XY and
velocity, prior XY command, presence flag and goal pose. Call
`output, carry = model.step(rgb, features, carry)`, initially with
`carry=None`. Output XY becomes a position target in pixels via
`(output[:, :2].clamp(-1, 1) + 1) * 256`. Channel 15 gives the STOP score.
Only the kinematic run trains channels 2–14. The online path skips image
generation.

A terminal observation trains only STOP. Other observations train the
next XY command and negative STOP, plus any selected consequence target.
The RGB branch scores the next frame over the target and padded regions
around the moving objects. The masks and block state never enter the
policy inputs. The command-only run zeros the 13 successor losses and retains
the command and STOP coefficients.
