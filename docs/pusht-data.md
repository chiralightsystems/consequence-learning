# Push-T data and simulator

Use the [PhysiCalWorld dataset](https://huggingface.co/datasets/physical-world/physical-world-dataset-release)
and [simulator](https://github.com/physical-world/physical-world-release)
from [Luo et al.](https://arxiv.org/abs/2610.30125). The data are published
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Training
selects a subset and regenerates images and labels by replay. Download the dataset
and simulator separately. Our [mask renderer](../consequence/pusht/coverage.py)
adapts the goal polygon drawing from PhysiCalWorld and
[Diffusion Policy](https://github.com/real-stanford/diffusion_policy).
[NOTICE](../NOTICE) includes both MIT notices.

## Setup

From this repository's root in the Push-T environment, run

```bash
mkdir -p data
git clone https://github.com/physical-world/physical-world-release.git data/physical-world-release
git -C data/physical-world-release checkout --detach 7c0487e28ee25e12df89b898c4244bd9c9491077
python -m consequence.pusht.prepare data
```

The helper downloads the manifest and all 30 rollout shards from revision
`9fd6e9d195a8a779386e15bf08a939ffbd7f0740` (10.2 GB of tar archives).
It verifies new archives by SHA-256 and unpacks one at a time under
`data/pusht/fresh_iid/rollouts`. Existing groups are opened and checked
for layout. To resume after interruption, repeat the command. You can also
use an existing copy of the release with the same directory layout.
The additional validation mask archives are unnecessary. The simulator
loader checks the SHA-256 of `env/pusht.py` before loading that file.

For a CPU check of the exact sample order and one rendered example, run

```bash
SDL_VIDEODRIVER=dummy python -m unittest discover -s tests -p 'test_pusht_data*.py'
```

The integration test skips when the dataset or simulator is absent.
For an existing installation, set `PUSHT_MANIFEST` and `PUSHT_SIMULATOR`
to override the two paths for that test. For training and evaluation, set the
corresponding paths in your JSON config.

## Split and sampling

Use the 27 training shards (135 centers of mass), selecting successful
demonstrations with command noise standard deviation at most 2.5 pixels.
Reserve episode IDs 19, 113, 255, 313 and 422 for the small evaluation panel.
This leaves 9,139 training episodes. The full evaluation uses ten starts
per unseen center of mass from the last three shards. Exact IDs and the
separate small panel are in [the evaluator](../consequence/pusht/evaluate.py).

For a zero-based epoch index `e`, permute the eligible IDs in release order
with `numpy.random.default_rng([23, e])`. Form consecutive groups of 64,
drop the tail of 51 and take the first 16 from each group. This reproduces
142 updates per shuffle. The first 5,120 updates match across treatments.
Only the image treatment uses all 8,192. The [schedule](../configs/pusht-schedule.json)
contains the filters, seed and digests of the ordered IDs and complete
8,192 × 16 selection, serialized as little-endian unsigned 16-bit integers.

## Replay

The loader reads the recorded states and actions, reproduces the collector's
float32 command conversion and replays the 100 Hz simulation at ten substeps
per action. Each demonstration with T commands supplies T+1 observations
including the terminal pose. Replay checks the six position and velocity
entries exactly and permits one float32 ULP of angle difference. It checks
terminal coverage and compares the rendered trajectory with a pose-only run.

The image treatment computes loss weights on a separate 512-pixel canvas
from the goal and the previous and current block and pusher bounds plus
a 32-pixel margin. Area resampling gives fractional coverage at 112 × 112.
The policy never receives the mask, block state or mass placement.
