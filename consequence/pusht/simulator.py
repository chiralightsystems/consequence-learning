"""Offscreen replay and closed-loop scoring with PhysiCalWorld's published simulator."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import runpy

import numpy as np

from .coverage import CoverageRenderer
from .release import EpisodeRef, release_initial_state


RELEASE_REVISION = "7c0487e28ee25e12df89b898c4244bd9c9491077"
ENV_SHA256 = "20ab5ce0a38ab047bdad821851db37feff3b07a5fccaf9d7e37e6874df872a87"
DEFAULT_GOAL_POSE = (256.0, 256.0, np.pi / 4)
CONTROL_HZ = 10


# The released polygon partitions touch along one edge and have disjoint interiors.
_LOCAL_RECTANGLES = np.array([
    [[-60, 0], [60, 0], [60, 30], [-60, 30]],
    [[-15, 30], [15, 30], [15, 120], [-15, 120]],
], dtype=np.float64)
_BLOCK_AREA = 120 * 30 + 30 * 90


def _rectangles(pose: np.ndarray) -> np.ndarray:
    x, y, theta = pose
    c, s = np.cos(theta), np.sin(theta)
    return _LOCAL_RECTANGLES @ np.array([[c, s], [-s, c]]) + [x, y]


def _cross(u: np.ndarray, v: np.ndarray) -> float:
    return float(u[0] * v[1] - u[1] * v[0])


def _intersection_area(subject: np.ndarray, clip: np.ndarray) -> float:
    """Clip a convex polygon against each oriented edge, then use the shoelace area."""
    vertices = list(subject)
    for edge_start, edge_end in zip(clip, np.roll(clip, -1, axis=0), strict=True):
        if not vertices:
            return 0.0
        edge = edge_end - edge_start
        incoming, vertices = vertices, []
        previous = incoming[-1]
        side_previous = _cross(edge, previous - edge_start)
        for vertex in incoming:
            side = _cross(edge, vertex - edge_start)
            if (side >= 0) != (side_previous >= 0):
                fraction = side_previous / (side_previous - side)
                vertices.append(previous + fraction * (vertex - previous))
            if side >= 0:
                vertices.append(vertex)
            previous, side_previous = vertex, side
    return abs(sum(_cross(a, b) for a, b in zip(vertices, vertices[1:] + vertices[:1], strict=True))) / 2


def goal_coverage(pose: np.ndarray, goal_pose: np.ndarray) -> float:
    """Measure the fraction of target T-block area covered by the current T-block."""
    current, goal = _rectangles(pose), _rectangles(goal_pose)
    area = sum(_intersection_area(subject, clip) for subject in current for clip in goal)
    return float(np.clip(area / _BLOCK_AREA, 0, 1))


@dataclass(frozen=True)
class Reset:
    state: np.ndarray
    cog_seed: int
    cog_local_normed: np.ndarray


@dataclass(frozen=True)
class Frame:
    rgb: np.ndarray | None
    state: np.ndarray
    golden_state: np.ndarray

    @property
    def pusher_xy(self):
        return self.state[:2]

    @property
    def block_pose(self):
        return self.state[2:5]


@dataclass(frozen=True)
class Episode:
    ref: EpisodeRef
    reset: Reset
    commands: np.ndarray
    goal_pose: np.ndarray
    golden_states: np.ndarray

    def __len__(self):
        return len(self.commands)


@dataclass(frozen=True)
class Capture:
    episode: Episode
    rgb: np.ndarray
    coverage: np.ndarray | None


def released_simulator_factory(checkout, revision=RELEASE_REVISION, *, render=True):
    """Use only the pinned simulator file, including when obtained outside Git."""
    source = Path(checkout) / "env" / "pusht.py"
    content = source.read_bytes().replace(b"\r\n", b"\n")
    if revision != RELEASE_REVISION or sha256(content).hexdigest() != ENV_SHA256:
        raise ValueError(f"Expected the unmodified PhysiCalWorld simulator at {RELEASE_REVISION}")
    if version("pymunk") != "6.11.1":
        raise RuntimeError("The recorded physics require pymunk==6.11.1")
    env_cls = runpy.run_path(str(source))["PushTEnv"]
    if not render:
        class PoseOnly(env_cls):
            def render(self):
                return None

        env_cls = PoseOnly
    return lambda: env_cls(render_size=224)


class _GoldenSimulator:
    """Keep simulator-only training labels separate from the policy observation."""

    def __init__(self, env):
        self.env = env
        if (env.control_hz, env.sim_hz) != (CONTROL_HZ, 100):
            raise ValueError("Expected ten physics steps per control command")

    def _frame(self, rgb, state):
        block = self.env.block
        # Velocity of the rendered origin differs from velocity at the hidden CoM.
        golden = np.array([*state[2:5], *block.velocity_at_local_point((0, 0)), block.angular_velocity,
                           *state[:2], *state[5:7]], dtype=np.float32)
        return Frame(rgb, state, golden)

    def reset(self, reset):
        return self._frame(*self.env.reset(reset.state, reset.cog_seed, reset.cog_local_normed))

    def step(self, command):
        return self._frame(*self.env.step(command))


def golden_simulator_factory(checkout):
    factory = released_simulator_factory(checkout, render=False)
    return lambda: _GoldenSimulator(factory())


def load_golden_episode(release, factory, entry, *, allow_one_ulp_replay_angle=False,
                        rgb=None, coverage=None):
    """Replay the exact noisy commands to recover the missing terminal observation."""
    episode = release._episode_view(entry.ref.episode_id)
    if episode.ref != entry.ref or len(episode) != entry.length or entry.length < 1:
        raise ValueError(f"Release metadata mismatch for episode {entry.ref.episode_id}")
    recorded = np.concatenate((episode.state, episode.agent_vel), axis=1)
    commands = episode.executed_action
    if not np.isfinite(commands).all() or not np.isfinite(recorded).all():
        raise ValueError("Nonfinite demonstration")
    reset = Reset(release_initial_state(entry.ref.reset_seed), entry.ref.cog_seed,
                  episode.cog_local_normed)
    sim = factory()
    frame = sim.reset(reset)
    mask = CoverageRenderer(sim.env, coverage.shape[1]) if coverage is not None else None
    states = np.empty((len(commands) + 1, 10), dtype=np.float32)
    for tick in range(len(states)):
        states[tick] = frame.golden_state
        if rgb is not None:
            np.copyto(rgb[tick], frame.rgb, casting="no")
        if mask is not None:
            coverage[tick] = mask.render()
        if tick == len(commands):
            break
        row = recorded[tick]
        if not np.array_equal(frame.state, row):
            if not (allow_one_ulp_replay_angle and np.isfinite(frame.state[4])
                    and np.array_equal(frame.state[:4], row[:4])
                    and np.array_equal(frame.state[5:], row[5:])
                    and frame.state[4] == np.nextafter(row[4], frame.state[4], dtype=np.float32)):
                raise ValueError(f"Episode {entry.ref.episode_id} replay differs at tick {tick}")
        frame = sim.step(commands[tick])
    score = goal_coverage(frame.block_pose, np.array(DEFAULT_GOAL_POSE))
    if not np.isfinite(states).all() or score <= 0.95 or abs(score - entry.final_coverage) > 2e-5:
        raise ValueError(f"Episode {entry.ref.episode_id} failed terminal verification")
    return Episode(entry.ref, reset, commands, np.array(DEFAULT_GOAL_POSE, dtype=np.float32), states)


def episode_replayer(checkout, frame_size, image):
    rendered = released_simulator_factory(checkout)
    reference = golden_simulator_factory(checkout)

    def replay(release, entry, *, allow_one_ulp_replay_angle):
        shape = (entry.length + 1, frame_size, frame_size)
        rgb = np.empty((*shape, 3), dtype=np.uint8)
        coverage = np.empty(shape, dtype=np.float16) if image else None
        env = rendered()
        env.render_size = frame_size
        captured = load_golden_episode(
            release, lambda: _GoldenSimulator(env), entry,
            allow_one_ulp_replay_angle=allow_one_ulp_replay_angle, rgb=rgb, coverage=coverage)
        # A second, pose-only replay guards against rendering changing the dynamics.
        sim = reference()
        frame = sim.reset(captured.reset)
        for tick, expected in enumerate(captured.golden_states):
            if not np.array_equal(frame.golden_state, expected):
                raise ValueError(f"Rendering changed episode {entry.ref.episode_id} at boundary {tick}")
            if tick < len(captured):
                frame = sim.step(captured.commands[tick])
        return Capture(captured, rgb, coverage)

    return replay
