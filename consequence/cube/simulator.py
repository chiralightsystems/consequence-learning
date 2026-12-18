"""CPU-only adapter executing the pinned, unchanged H-JEPA Cube environment."""

import importlib
import importlib.util
from pathlib import Path
import sys
import types

import numpy as np

from consequence.cube.common import cpu_environment, verify_checkout


def load_official_simulator(checkout):
    cpu_environment()
    checkout = verify_checkout(checkout)
    root = checkout / "stable_worldmodel"
    existing = sys.modules.get("stable_worldmodel")
    if existing is not None and getattr(existing, "_visual_cube_checkout", None) != str(checkout):
        raise RuntimeError("Cube simulator requires an isolated process")
    if existing is None:
        for name, path in (("stable_worldmodel", root), ("stable_worldmodel.envs", root / "envs"),
                           ("stable_worldmodel.envs.ogbench", root / "envs/ogbench")):
            package = types.ModuleType(name)
            package.__path__ = [str(path)]
            package.__package__ = name
            package.__spec__ = importlib.util.spec_from_loader(name, loader=None, is_package=True)
            package._visual_cube_checkout = str(checkout)
            sys.modules[name] = package
        package = sys.modules["stable_worldmodel"]
        package.utils = importlib.import_module("stable_worldmodel.utils")
        package.spaces = importlib.import_module("stable_worldmodel.spaces")
    return importlib.import_module("stable_worldmodel.envs.ogbench.cube_env").CubeEnv


def telemetry(info):
    yaw = float(np.asarray(info["proprio/effector_yaw"]).reshape(-1)[0])
    values = [info["proprio/joint_pos"], info["proprio/joint_vel"], info["proprio/effector_pos"],
              [np.cos(yaw), np.sin(yaw)], info["proprio/gripper_opening"],
              info["proprio/gripper_contact"], info["proprio/gripper_vel"]]
    result = np.concatenate(values).astype(np.float32)
    if result.shape != (20,) or not np.isfinite(result).all():
        raise ValueError("Invalid twenty-coordinate robot self-observation")
    return result


class VisualCube:
    def __init__(self, checkout, *, collection=False):
        self.collection = bool(collection)
        env_class = load_official_simulator(checkout)
        options = dict(env_type="single", ob_type="states", multiview=False,
                       width=224, height=224, visualize_info=False,
                       mode="data_collection" if collection else "task",
                       terminate_at_goal=not collection)
        self.env = env_class(**options)
        self.base = self.env.unwrapped
        self.steps = 0
        self.goal_rgb = np.zeros((224, 224, 3), np.uint8)
        self.goal_pos = None
        self.goal_quat = None
        self.variation_values = {}
        for name in self.env.variation_space.names():
            item = self.env.variation_space
            for part in name.split("."):
                item = item[part]
            self.variation_values[name] = np.asarray(item.value).copy()

    def reset(self, seed):
        np.random.seed(int(seed))
        # The pinned CubeEnv.reset consumes its seed without forwarding it to
        # Gymnasium. Bind the underlying robot sampler explicitly as well.
        self.base._np_random = np.random.default_rng(int(seed))
        self.base._np_random_seed = int(seed)
        self.env.action_space.seed(int(seed))
        variations = dict(self.variation_values)
        if self.collection:
            # The released reset reseeds its variation space with entropy. Bind
            # the same four uniform default variations explicitly for replay.
            rng = np.random.default_rng(int(seed))
            for name in ("cube.start_position", "cube.start_yaw", "cube.goal_position", "cube.goal_yaw"):
                item = self.env.variation_space
                for part in name.split("."):
                    item = item[part]
                variations[name] = rng.uniform(item.low, item.high)
        ob, info = self.env.reset(seed=int(seed), options={"variation_values": variations})
        if (self.base.model.nq, self.base.model.nv, self.base.model.nu) != (21, 20, 7):
            raise ValueError("Unexpected official single-Cube robot geometry")
        self.steps = 0
        return ob, info

    def reset_case(self, case, seed=0):
        self.reset(seed)
        self.base.set_state(np.asarray(case["qpos"]), np.asarray(case["qvel"]))
        self.goal_pos = np.asarray(case["goal_pos"], dtype=np.float64)
        self.goal_quat = np.asarray(case["goal_quat"], dtype=np.float64)
        self.base.set_target_pos(cube_id=0, target_pos=self.goal_pos, target_quat=self.goal_quat)
        self.goal_rgb = np.asarray(case["goal_rgb"], dtype=np.uint8).copy()
        self.base.post_step()
        return self.observation()

    def observation(self, info=None, *, terminated=False, truncated=False, render=True):
        info = self.base.compute_ob_info() if info is None else info
        block = np.asarray(info["privileged/block_0_pos"], dtype=np.float64)
        distance = float(np.linalg.norm(block - self.goal_pos)) if self.goal_pos is not None else None
        success = bool(distance is not None and distance <= 0.04)
        return {"rgb": np.asarray(self.base.render()).copy() if render else None,
                "proprio": telemetry(info), "goal_rgb": self.goal_rgb,
                "success": success, "terminated": bool(terminated), "truncated": bool(truncated),
                "steps": self.steps, "goal_distance": distance,
                "diagnostics": {"qpos": self.base.data.qpos.copy(), "qvel": self.base.data.qvel.copy(),
                                "block_pos": block.copy()}}

    def step(self, command, *, render=True):
        command = np.asarray(command, dtype=np.float32)
        if command.shape != (5,) or not np.isfinite(command).all():
            raise ValueError("Cube command must have five finite normalized coordinates")
        command = np.clip(command, self.env.action_space.low, self.env.action_space.high)
        _, _, terminated, truncated, info = self.env.step(command)
        self.steps += 1
        return self.observation(info, terminated=terminated, truncated=truncated, render=render)

    def snapshot(self):
        import mujoco
        spec = int(mujoco.mjtState.mjSTATE_INTEGRATION)
        values = np.empty(mujoco.mj_stateSize(self.base.model, spec), dtype=np.float64)
        mujoco.mj_getState(self.base.model, self.base.data, values, spec)
        copied = mujoco.MjData(self.base.model)
        mujoco.mj_copyData(copied, self.base.model, self.base.data)
        # mj_step publishes some derived poses from its last pre-integration
        # forward pass. Those cached poses enter the released relative-action
        # controller and renderer, so an exact in-process branch copies MjData.
        return {"integration_state": values, "state_spec": spec, "steps": self.steps,
                "data": copied}

    def restore(self, snapshot):
        import mujoco
        if "data" in snapshot:
            mujoco.mj_copyData(self.base.data, self.base.model, snapshot["data"])
            self.steps = int(snapshot["steps"])
            return
        mujoco.mj_setState(self.base.model, self.base.data, snapshot["integration_state"], snapshot["state_spec"])
        mujoco.mj_forward(self.base.model, self.base.data)
        mujoco.mj_setState(self.base.model, self.base.data, snapshot["integration_state"], snapshot["state_spec"])
        self.steps = int(snapshot["steps"])

    def close(self):
        self.env.close()
