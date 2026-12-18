# Consequence Learning for Adaptive World Models

[Paper](paper/predict_the_next_frame.pdf) · [Push-T](docs/pusht.md) · [Cube-Single](docs/cube.md) · [Recorded results](results/README.md) · [Model weights on Hugging Face](https://huggingface.co/Kairalite/consequence-learning) · [Credits](NOTICE) · [Kai@chiralight.com](mailto:Kai@chiralight.com)

> **Tasks and data.** We replayed [**PhysiCalWorld**](https://huggingface.co/datasets/physical-world/physical-world-dataset-release) demonstrations (Luo et al.) in their variant of [**Diffusion Policy**](https://github.com/real-stanford/diffusion_policy)'s Push-T simulator (Chi et al.). For Cube-Single we generated demonstrations with [**OGBench**](https://github.com/seohongpark/ogbench) (Park et al.) and evaluated on 50 [**H-JEPA**](https://huggingface.co/datasets/jepa-world-models/h-jepa) tasks (Zhang et al.). The PhysiCalWorld and H-JEPA data are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
>
> **Model.** We use [**Gated DeltaNet-2**](https://arxiv.org/abs/2605.22791) by Hatamizadeh, Choi and Kautz. [**Flash Linear Attention**](https://github.com/fla-org/flash-linear-attention/tree/v0.6.1) by Yang, Zhang, Li and contributors supplies the layer, kernels, cache and fused normalization.
>
> **Optimizer.** Our PyTorch optimizer implements a variant of [**NorMuon**](https://arxiv.org/abs/2510.05491) by Zichong Li et al. It builds on Keller Jordan’s [**Muon**](https://github.com/KellerJordan/Muon) and draws on the [**modded-nanogpt**](https://github.com/KellerJordan/modded-nanogpt) contributors’ work on normalization for rectangular matrices.

**What changes if you ask a robot to predict what its next command will do?**

On 150 Push-T starts with unseen centers of mass, imitating commands and STOP reached **50 goals**. Add next-frame prediction and that becomes **137**. Predict the next kinematic state and it becomes **150**. Same controller, same initial weights on shared layers, same 5,120 updates, same demonstration order.

![Three controllers on the same held-out start. The baseline misses. The RGB policy stops at 123 commands and the kinematic policy at 90.](docs/pusht-comparison.png)

*The faint green T is the target. Percentages show coverage. The RGB row uses the longer 8,192-update run. The final demonstration command was number 110.*

## What the controller sees

Push the same T in the same spot and it can turn in opposite directions. [PhysiCalWorld](https://physical-world.github.io/) moves the center of mass inside the block without changing its appearance. We train on 135 placements and hold out 15, with ten starts per held-out placement.

The policy gets one RGB image, pusher position and velocity, the previous command and the goal pose. It receives no center of mass, block coordinates or coverage score. Cube-Single uses the same design with an image goal and the robot's own joint, gripper and contact measurements.

If the actuator telemetry seems excessive, please visit [chiralight.com](https://chiralight.com) for motor-as-a-sensor technology.

## Results

| Task | Training targets alongside action and STOP | Updates | Clean goals reached | Noisy goals reached |
| --- | --- | ---: | ---: | ---: |
| Push-T | None | 5,120 | 50/150 | 52/150 |
| Push-T | Next kinematics | 5,120 | **150/150** | **149/150** |
| Push-T | Next RGB | 8,192 | **144/150** | **148/150** |
| Cube-Single | Next RGB and telemetry | 256 | **50/50** | — |

Push-T starts with a single hold at the initial pusher position. A reach means exceeding 95% target coverage within six times the demonstration length. The evaluator ignores early STOP requests. On clean starts the first request was correct in 117 kinematic trials and 132 RGB trials. Cube-Single allows 30 commands to move the cube within 4 cm of the target. It requires no release.

**Check the numbers with Python alone.** Run this from the repository root to recompute the reach counts at different budgets, first-STOP accuracy and timing statistics from the recorded trials.

```bash
python -m consequence.results
```

## One command per image

![Closed loop from a measured frame through an encoder, hybrid stack and decoder to one action. The prediction loss is used in training.](docs/loop.png)

The [512-wide stack](consequence/stack.py) repeats **Gated DeltaNet-2 → FFN → GRU → FFN** twice with independent weights. Training backpropagates through complete demonstrations. The next recorded frame or sensor reading supplies the consequence target. During rollouts we skip image generation and use the next measurement. Median batch-one latency on an RTX 5070 was **5.65 ms** for the RGB Push-T policy and **6.59 ms** for Cube-Single.

The fusion and decoder MLPs use ReLU². The feed-forward layers between GDN-2 and GRU use GELU.

> I forgot to tell the LLM to use RELU^2 in the core, feel free to run that ablation

## Run the experiments

The training and evaluation code targets Linux or WSL with Python 3.12 and a BF16-capable NVIDIA GPU. The experiments used PyTorch 2.14 with CUDA 13.0. Run from this checkout in a fresh environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -e '.[pusht]'
python -m unittest discover -s tests
```

- **[Push-T](docs/pusht.md)** — [prepare the data and simulator](docs/pusht-data.md), then train or evaluate the command, kinematic and RGB policies. Full episodes are replayed on demand.
- **[Cube-Single](docs/cube.md)** — generate 1,024 successful demonstrations and evaluate the 50 released image goals. The guide sets up a separate CPU environment for MuJoCo.
- **[Download and verify the weights](weights/README.md#download-and-verify)** — all five policies total 751 MB. Training from scratch requires no pretrained weights.
- **[Architecture and protocol](paper/predict_the_next_frame.pdf)** — pages 2–3 show the four block diagrams. The [LaTeX source](paper/predict_the_next_frame.tex) includes the figures and bibliography.

With a GPU selected, `python -m consequence.check_stack` checks gradients across time, padding, state reset and sequence versus single-step predictions.

*Predict the consequences of pixels, and the embeddings will follow.*

---

© 2026 Kai Yin · Code and weights under [Apache 2.0](LICENSE) · Paper and original figures under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
