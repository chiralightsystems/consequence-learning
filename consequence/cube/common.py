"""Shared Cube-Single data and simulator utilities."""

import hashlib
import json
import os
from pathlib import Path
import subprocess

REVISION = "97054ecaff83e13839195ec4b92d74c08a0127c5"
TASK_REVISION = "cc05cb8d2aaf9aec0d5364d073c6369ff760b60b"
TASK_SHA256 = "8880d7d72f0d044dcc3df0deab162f2488ff603a4cb01d472c5272d80a01a5e7"
PROPRIO_NAMES = tuple([f"joint_pos_{i}" for i in range(6)] +
                     [f"joint_vel_{i}" for i in range(6)] +
                     ["effector_x", "effector_y", "effector_z", "effector_yaw_cos",
                      "effector_yaw_sin", "gripper_opening", "gripper_contact", "gripper_vel"])


def load_json(path):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=pairs,
                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def identity(path):
    path = Path(path).resolve()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path), "size_bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def cpu_environment():
    os.environ.update(CUDA_VISIBLE_DEVICES="", MUJOCO_GL="osmesa", PYOPENGL_PLATFORM="osmesa",
                      JAX_PLATFORMS="cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false")
    for key, value in (("OMP_NUM_THREADS", "2"), ("OPENBLAS_NUM_THREADS", "1"),
                       ("MKL_NUM_THREADS", "1"), ("LP_NUM_THREADS", "2")):
        os.environ[key] = value


def verify_checkout(path):
    path = Path(path).resolve()
    revision = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise ValueError(f"Expected official Cube source {REVISION}; found {revision}")
    subprocess.run(["git", "-C", str(path), "diff", "--exit-code", "HEAD", "--", "stable_worldmodel"], check=True,
                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return path
