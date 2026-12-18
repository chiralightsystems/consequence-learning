# Consequence Learning for Adaptive World Models

These visual policies issue one deterministic command per observation. A ResNet-18 feeds two 512-wide Gated DeltaNet-2/GRU blocks. Both tasks use the same stack design and train from scratch. [The manifest](manifest.json) gives file sizes, SHA-256 digests and training steps.

| File | Task | Supervision | Updates |
| --- | --- | --- | ---: |
| `pusht-command.pt` | Push-T | XY and STOP | 5,120 |
| `pusht-kinematics.pt` | Push-T | XY, STOP and successor kinematics | 5,120 |
| `pusht-rgb-5120.pt` | Push-T | XY, STOP and next RGB, matched budget | 5,120 |
| `pusht-rgb.pt` | Push-T | XY, STOP and next RGB, final | 8,192 |
| `cube.pt` | Cube-Single | Action, STOP, successor telemetry and next RGB | 256 |

## Evaluation

On [PhysiCalWorld](https://physical-world.github.io/), the controller receives RGB, pusher telemetry, its prior command and a goal pose. It trains on 9,139 demonstrations across 135 center-of-mass placements. The 150 whole-task trials use 15 held-out placements and allow six times the demonstration length. A reach requires more than 95% target coverage. The evaluator rejects premature STOP requests.

The command baseline reached 50 goals and the kinematic policy reached 150. The two RGB exports came from the same training run, reaching 137 goals at update 5,120 and 144 at update 8,192. The 13 unsupervised scalar coordinates in the command and RGB models have no kinematic interpretation.

For Cube-Single, the controller receives the goal and current image plus telemetry and its prior command. It trained on 1,024 scripted successes and reached 50/50 [released simulation goals](https://huggingface.co/datasets/jepa-world-models/h-jepa) within 30 commands. The test ends on entering the 4 cm goal radius, independent of release or STOP.

## Use

Place the selected files and manifest in `weights/` under the companion code repository. For all five files, run `python -m consequence.verify_weights` there. See `docs/pusht.md` and `docs/cube.md` in the code repository for simulation setup. No weights are needed to train from scratch.

Each file contains only a PyTorch state dictionary, including sensor normalization buffers for Cube. Read with `torch.load(path, map_location="cpu", weights_only=True)`. For a training resume, use the trainer's full checkpoint with optimizer state.
