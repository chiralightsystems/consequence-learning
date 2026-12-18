"""CPU-only Cube simulator using JSON lines over standard input/output."""

import argparse
import base64
import json
import os
from pathlib import Path
import sys

import numpy as np

from consequence.cube.common import cpu_environment, load_json
from consequence.cube.simulator import VisualCube


def encode_image(value):
    value = np.asarray(value, dtype=np.uint8)
    return {"dtype": "uint8", "shape": list(value.shape),
            "base64": base64.b64encode(value.tobytes()).decode("ascii")}


def serializable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def observation(value, *, include_goal=False):
    result = dict(value)
    result.pop("diagnostics")
    result["rgb"] = encode_image(result["rgb"])
    if include_goal:
        result["goal_rgb"] = encode_image(result["goal_rgb"])
    else:
        result.pop("goal_rgb", None)
    return result


def emit(value):
    print(json.dumps(value, default=serializable, allow_nan=False, separators=(",", ":")), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkout", required=True)
    parser.add_argument("--cohort", required=True)
    args = parser.parse_args()
    cpu_environment()
    cohort_path = Path(args.cohort)
    cohort = load_json(cohort_path)
    if cohort["format"] != "visual_cube_cohort_v1":
        raise ValueError("Unexpected Cube cohort")
    simulator = VisualCube(args.checkout)
    emit({"event": "ready", "metadata": {"protocol": 1, "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
                                           "rgb_shape": [224, 224, 3], "proprio_shape": [20],
                                           "command_shape": [5], "case_count": len(cohort["episodes"])}})
    try:
        for line in sys.stdin:
            request = json.loads(line)
            try:
                operation = request["operation"]
                if operation == "reset_case":
                    index, seed = int(request["index"]), int(request["seed"])
                    with np.load(cohort_path.parent / cohort["episodes"][index]["path"], allow_pickle=False) as data:
                        case = {key: data[key].copy() for key in data.files}
                    value = simulator.reset_case(case, seed)
                    for key in ("qpos", "qvel"):
                        if not np.allclose(value["diagnostics"][key], case[key], atol=1e-10, rtol=0):
                            raise ValueError(f"Case {index} did not reset {key} exactly")
                    result = observation(value, include_goal=True)
                elif operation == "step":
                    result = observation(simulator.step(request["command"]))
                elif operation == "close":
                    emit({"id": request["id"], "ok": True, "result": {}})
                    break
                else:
                    raise ValueError("Unknown simulator operation")
                emit({"id": request["id"], "ok": True, "result": result})
            except Exception as error:
                emit({"id": request.get("id"), "ok": False,
                      "error": {"type": type(error).__name__, "message": str(error)}})
    finally:
        simulator.close()


if __name__ == "__main__":
    main()
