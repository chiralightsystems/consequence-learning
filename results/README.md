# Recorded evaluation results

Run `python -m consequence.results` at the repository root. The script uses the Python standard library and reads the published evaluations. To run the simulator yourself, use the [Push-T](../docs/pusht.md) or [Cube-Single](../docs/cube.md) instructions.

- [Push-T](pusht.csv) contains 150 matched starts per checkpoint and input condition. Each row identifies the demonstration, center-of-mass placement, reset seed, reference length, actual command count, first successful command, peak coverage and STOP behavior. The initial hold counts as one command. Empty first-reach or first-STOP fields mean no event within the budget. The evaluator accepts STOP only above 95% coverage. First requests can be early, correct, late after losing coverage, or absent. The noisy condition perturbs both the camera and actuator measurements.
- [Cube-Single](cube.csv) contains 50 released image targets. Distances are in meters. Episodes end when the cube is within 4 cm of its target or after 30 commands. Neither release nor STOP is required for the reach metric.
- The timing records contain nanoseconds per command during batch-one replay on a GeForce RTX 5070. The controller reads host RGB and telemetry, updates its state and returns a host-ready decision. Rendering and physics are outside the timer. Per-episode setup, forced holds and terminal probes have separate fields. The reported steady-state statistics exclude the first free decision in each episode. One decision produces one action. See the [paper](../paper/predict_the_next_frame.pdf) for full timing boundaries and protocol comparisons.

These compact records omit model payloads, installation paths, full state traces and simulator images. The Push-T starts come from the [PhysiCalWorld release](https://huggingface.co/datasets/physical-world/physical-world-dataset-release). The [data guide](../docs/pusht-data.md) describes selection and replay.

## Measure latency on your GPU

Run the clean evaluations in the task guides first. These commands replay the actions recorded by your evaluation so that single-trial timing follows the original trajectory even when batched inference rounds differently. The script warms up on at least 100 decisions before collecting times.

```bash
python -m consequence.latency pusht weights/pusht-rgb.pt \
  runs/eval-rgb/evaluations/step-008192/clean runs/rgb-timing.json \
  --config configs/pusht-rgb.json
python -m consequence.latency cube weights/cube.pt runs/cube-eval runs/cube-timing.json
```
