"""Fractional loss weights for the block, pusher, goal and recently vacated pixels."""

import numpy as np

NATIVE_CANVAS_SIZE = 512
REGION_MARGIN_PX = 32


def fractional_area_coverage(native_mask: np.ndarray, frame_size: int) -> np.ndarray:
    """Average a binary native semantic raster without uint8 resize rounding."""
    import cv2

    if (native_mask.ndim != 2 or native_mask.shape[0] != native_mask.shape[1]
            or native_mask.dtype != np.uint8):
        raise ValueError("expected a square binary uint8 semantic raster")
    if type(frame_size) is not int or not 1 <= frame_size <= len(native_mask):
        raise ValueError("expected a positive downsampled mask size")
    area = cv2.resize(native_mask.astype(np.float32) / 255.0,
                      (frame_size, frame_size), interpolation=cv2.INTER_AREA)
    return np.clip(area, 0.0, 1.0).astype(np.float16)


class CoverageRenderer:
    """Read-only object geometry on a separate surface; does not step physics."""

    def __init__(self, env, frame_size: int):
        import pygame
        import pymunk
        import pymunk.pygame_util

        self._env = env
        self._frame_size = frame_size
        self._previous_bounds = ()
        self._goal_pose = np.asarray(env.goal_pose).copy()
        self._goal = pygame.Surface((NATIVE_CANVAS_SIZE, NATIVE_CANVAS_SIZE))
        self._goal.fill((0, 0, 0))
        # Adapted from PhysiCalWorld's env/pusht.py and Diffusion Policy.
        # Draw the goal on an isolated binary mask. See NOTICE for both MIT credits.
        goal = pymunk.Body(1, pymunk.moment_for_box(1, (50, 100)))
        goal.position = env.goal_pose[:2].tolist()
        goal.angle = env.goal_pose[2]
        for shape in env.block.shapes:
            points = [pymunk.pygame_util.to_pygame(goal.local_to_world(v), self._goal)
                      for v in shape.get_vertices()]
            pygame.draw.polygon(self._goal, (255, 255, 255), points + [points[0]])

    def _bounds(self):
        verts = [self._env.block.local_to_world(v)
                 for shape in self._env.block.shapes for v in shape.get_vertices()]
        block_extent = REGION_MARGIN_PX + 2
        block = (min(v.x for v in verts) - block_extent,
                 min(v.y for v in verts) - block_extent,
                 max(v.x for v in verts) + block_extent,
                 max(v.y for v in verts) + block_extent)
        cx, cy = round(self._env.agent.position.x), round(self._env.agent.position.y)
        pusher_extent = REGION_MARGIN_PX + 15
        pusher = (cx - pusher_extent, cy - pusher_extent,
                  cx + pusher_extent, cy + pusher_extent)
        return block, pusher

    def render(self) -> np.ndarray:
        import pygame

        if not np.array_equal(np.asarray(self._env.goal_pose), self._goal_pose):
            raise ValueError("goal changed while collecting one verified episode")
        canvas = self._goal.copy()
        bounds = self._bounds()
        for x0, y0, x1, y1 in (*self._previous_bounds, *bounds):
            lo = np.maximum(np.floor((x0, y0)).astype(np.int64), 0)
            hi = np.minimum(np.ceil((x1, y1)).astype(np.int64), NATIVE_CANVAS_SIZE)
            if np.all(hi > lo):
                pygame.draw.rect(canvas, (255, 255, 255),
                                 (int(lo[0]), int(lo[1]), int(hi[0] - lo[0]), int(hi[1] - lo[1])))
        self._previous_bounds = bounds
        native = pygame.surfarray.array3d(canvas)[:, :, 0].T
        return fractional_area_coverage(native, self._frame_size)
