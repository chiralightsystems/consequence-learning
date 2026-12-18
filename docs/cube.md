# Cube-Single

The 512-wide policy reached **50/50** image goals after **256 updates**.
It used 15–20 commands per trial, averaging 17.16. This is the grasp-centered
30-command evaluation from [H-JEPA](https://github.com/kevinghst/H-JEPA).
We run H-JEPA's checkout of [stable-worldmodel](https://arxiv.org/abs/2605.21800)
by Maes et al. with [MuJoCo](https://github.com/google-deepmind/mujoco).
The arm must bring the cube within 4 cm of the goal. Release and orientation
do not enter the score.

## Environment

Run commands from the repository root on Linux or WSL. Use the main CUDA
Python environment for training and policy inference. The CPU simulator uses
a separate Python 3.11 environment so it can use its own MuJoCo and Pymunk
versions. Install the system packages `libosmesa6`, `libgl1` and `libglfw3`
on Ubuntu if missing.

```bash
python3.11 -m venv .venv-cube
sim=.venv-cube/bin/python
$sim -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1
$sim -m pip install numpy==1.26.4 ogbench==1.2.1 gymnasium==1.2.3 \
    mujoco==3.14.0 dm-control==1.0.47 PyOpenGL==3.1.10 pygame==2.6.1 \
    pymunk==7.3.1 shapely==2.2.0 loguru==0.8.0
mkdir -p data
git clone --filter=blob:none https://github.com/kevinghst/H-JEPA.git data/H-JEPA
git -C data/H-JEPA checkout --detach 97054ecaff83e13839195ec4b92d74c08a0127c5
```

## Score a trained policy

[Download the released weights](../weights/README.md#download-and-verify) for the `weights/cube.pt` example.

Fetch the [released task file](https://huggingface.co/datasets/jepa-world-models/h-jepa)
once. Conversion checks the SHA-256 before reading the file. The evaluation
command accepts either a raw state dictionary or a full training checkpoint.
Both contain the training-set telemetry normalization.

```bash
asset=eval_trajs/ogbench/goal_offset_20_pickup_val.pt
curl -fL "https://huggingface.co/datasets/jepa-world-models/h-jepa/resolve/cc05cb8d2aaf9aec0d5364d073c6369ff760b60b/$asset" \
    -o data/cube-tasks.pt
.venv-cube/bin/python -m consequence.cube.prepare cohort \
    --asset data/cube-tasks.pt --output data/cube-test
python -m consequence.cube.evaluate --checkpoint weights/cube.pt \
    --checkout data/H-JEPA --cohort data/cube-test --python .venv-cube/bin/python \
    --output runs/cube-eval
```

Each trial starts with empty policy state. The simulator resets to the first
recorded robot and cube state and uses the final frame as the goal. The policy
sees 224×224 RGB, the goal image, 20 robot measurements, the last five-axis
command and its validity flag. Object poses are used only by the simulator
and scorer.

Every command consumes fresh feedback. Early STOP requests are recorded and
ignored. Once the measured cube enters the goal radius the evaluator queries
STOP one final time without moving the robot. The reported checkpoint asked
to stop on three goal observations, twice as its first request. See
`results.json` and the per-case `.npz` files for goal distances, commands and
STOP scores.

## Reproduce training

The OGBench scripted expert generates 1,024 demonstrations from fresh seeds.
It uses segment duration 0.4, command noise 0.1 and smoothing 0.5. Collection
starts at seed 200000. The reference set ends at 201024 and skips 200179,
which already lay inside the success radius. No training archive is needed.

```bash
.venv-cube/bin/python -m consequence.cube.prepare collect \
    --checkout data/H-JEPA --output data/cube-train --workers 4
python -m consequence.cube.train --corpus data/cube-train --output runs/cube
```

Each segment begins ten ticks before the grasp and ends nine ticks after it,
giving 20 observations and 19 applied commands. The last frame becomes the goal.
Full-episode backpropagation scores action, standardized next telemetry and
next-frame RGB with unit MSE weights. STOP MSE has weight 0.04. The final
observation scores only STOP. The seed pair is 42 and 17042 for initialization
and sampling. Both optimizers run at 0.0002 with 16 episodes per batch and
global gradient clipping at one.

The trainer saves `rolling.pt` every 64 updates and finishes with
`runs/cube/step-000256.pt`. To resume, pass `--resume runs/cube/rolling.pt`
with the same corpus and a fresh output directory. To score your own run,
substitute the final checkpoint and a fresh evaluation directory above.
