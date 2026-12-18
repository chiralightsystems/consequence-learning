"""Run MuJoCo in a CPU-only subprocess with an independent Python environment."""

import base64
import json
import os
from pathlib import Path
import subprocess

import numpy as np


class Simulator:
    def __init__(self, python, checkout, cohort):
        self.command = [str(python), "-B", "-u", "-m", "consequence.cube.worker",
                        "--checkout", str(checkout), "--cohort", str(cohort)]

    def __enter__(self):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", MUJOCO_GL="osmesa",
                   PYOPENGL_PLATFORM="osmesa", PYGAME_HIDE_SUPPORT_PROMPT="1",
                   OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   LP_NUM_THREADS="2", PYTHONPATH=str(Path(__file__).resolve().parents[2]))
        self.proc = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     env=env, text=True, encoding="utf-8", bufsize=1)
        try:
            if self._read().get("event") != "ready":
                raise RuntimeError("Simulator startup failed")
        except BaseException:
            self.close()
            raise
        return self

    def _read(self):
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("Cube simulator exited unexpectedly")
        return json.loads(line)

    def _call(self, op, **fields):
        print(json.dumps({"id": 0, "operation": op, **fields}, allow_nan=False),
              file=self.proc.stdin, flush=True)
        reply = self._read()
        if not reply["ok"]:
            raise RuntimeError(reply["error"])
        obs = reply["result"]
        for k in ("rgb", "goal_rgb"):
            if k in obs:
                data = base64.b64decode(obs[k]["base64"], validate=True)
                obs[k] = np.frombuffer(data, np.uint8).reshape(224, 224, 3).copy()
        obs["proprio"] = np.asarray(obs["proprio"], np.float32)
        return obs

    def reset_case(self, index, seed):
        return self._call("reset_case", index=index, seed=seed)

    def step(self, command):
        return self._call("step", command=command.tolist())

    def close(self):
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.proc.stdout.close()

    def __exit__(self, *args):
        self.close()
