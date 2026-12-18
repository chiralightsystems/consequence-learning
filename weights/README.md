---
license: apache-2.0
---

# Consequence Learning for Adaptive World Models

[Code](https://github.com/chiralightsystems/consequence-learning) · [Paper](https://github.com/chiralightsystems/consequence-learning/blob/main/paper/predict_the_next_frame.pdf) · [Recorded results](https://github.com/chiralightsystems/consequence-learning/tree/main/results) · [Weights](https://huggingface.co/Kairalite/consequence-learning/tree/main) · [Credits](https://huggingface.co/Kairalite/consequence-learning/blob/main/NOTICE) · [Kai@chiralight.com](mailto:Kai@chiralight.com)

> **Tasks and data.** We replayed [**PhysiCalWorld**](https://huggingface.co/datasets/physical-world/physical-world-dataset-release) demonstrations (Luo et al.) in their variant of [**Diffusion Policy**](https://github.com/real-stanford/diffusion_policy)'s Push-T simulator (Chi et al.). For Cube-Single we generated demonstrations with [**OGBench**](https://github.com/seohongpark/ogbench) (Park et al.) and evaluated on 50 [**H-JEPA**](https://huggingface.co/datasets/jepa-world-models/h-jepa) tasks (Zhang et al.). The PhysiCalWorld and H-JEPA data are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
>
> **Model.** We use [**Gated DeltaNet-2**](https://arxiv.org/abs/2605.22791) by Hatamizadeh, Choi and Kautz. [**Flash Linear Attention**](https://github.com/fla-org/flash-linear-attention/tree/v0.6.1) by Yang, Zhang, Li and contributors supplies the layer, kernels, cache and fused normalization.
>
> **Optimizer.** Our PyTorch optimizer implements a variant of [**NorMuon**](https://arxiv.org/abs/2510.05491) by Zichong Li et al. It builds on Keller Jordan’s [**Muon**](https://github.com/KellerJordan/Muon) and draws on the [**modded-nanogpt**](https://github.com/KellerJordan/modded-nanogpt) contributors’ work on normalization for rectangular matrices.

These visual policies issue one deterministic command per observation. A ResNet-18 feeds two 512-wide Gated DeltaNet-2/GRU blocks. Both tasks use the same stack design and train from scratch. [The manifest](https://huggingface.co/Kairalite/consequence-learning/blob/main/manifest.json) gives file sizes, SHA-256 digests and training steps.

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

## Download and verify

From the root of the [companion GitHub repository](https://github.com/chiralightsystems/consequence-learning), use the Hugging Face CLI to fetch all five checkpoints (751 MB). For private access, first run `hf auth login` with an account that can read the model.

```bash
hf download Kairalite/consequence-learning --revision d643fd2dd24158c418e48b661afc160929b1764e --include "*.pt" --local-dir weights
python -m consequence.verify_weights
```

The download pins the [original weight release](https://huggingface.co/Kairalite/consequence-learning/tree/d643fd2dd24158c418e48b661afc160929b1764e). The verifier checks each file against the sizes and SHA-256 hashes in the [matching code revision](https://github.com/chiralightsystems/consequence-learning/tree/9d625fad8d21230c9b85c0f451429f550d4771a0) under `weights/manifest.json`.

Follow the [Push-T](https://github.com/chiralightsystems/consequence-learning/blob/main/docs/pusht.md) or [Cube-Single](https://github.com/chiralightsystems/consequence-learning/blob/main/docs/cube.md) guide to run the simulator. Training from scratch requires no pretrained weights.

Each file contains only a PyTorch state dictionary, including sensor normalization buffers for Cube. Read with `torch.load(path, map_location="cpu", weights_only=True)`. For a training resume, use the trainer's full checkpoint with optimizer state.

---

© 2026 Kai Yin · Code and weights under [Apache 2.0](https://huggingface.co/Kairalite/consequence-learning/blob/main/LICENSE) · Paper and original figures under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
