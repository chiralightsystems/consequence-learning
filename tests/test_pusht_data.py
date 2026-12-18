"""Small deterministic checks and one optional released-data replay."""

from pathlib import Path
import os
import unittest

import numpy as np

from consequence.pusht.data import scheduled_ids
from consequence.pusht.image_data import ImagePushTData
from consequence.pusht.release import PushTRelease
from consequence.pusht.simulator import goal_coverage, episode_replayer


MANIFEST = Path(os.getenv("PUSHT_MANIFEST", "data/pusht/fresh_iid/manifest.json"))
SIMULATOR = Path(os.getenv("PUSHT_SIMULATOR", "data/physical-world-release"))


class PushTDataTests(unittest.TestCase):
    def test_sampler_epoch_boundary(self):
        rows = scheduled_ids(list(range(9139)), 23)
        self.assertEqual(len(rows), 8192)
        self.assertEqual(rows[0][:4], [5494, 5089, 6006, 2786])
        self.assertEqual(rows[142][:4], [9081, 342, 7685, 7930])
        self.assertEqual(len(set(i for row in rows[:142] for i in row)), 142 * 16)

    def test_coverage(self):
        goal = np.array([256., 256., np.pi / 4])
        self.assertAlmostEqual(goal_coverage(goal, goal), 1.)
        self.assertEqual(goal_coverage(goal + [300., 0., 0.], goal), 0.)

    @unittest.skipUnless(MANIFEST.exists() and (SIMULATOR / "env/pusht.py").exists(),
                         "Requires the local PhysiCalWorld dataset and simulator")
    def test_release_schedule_and_replay(self):
        loader = ImagePushTData("configs/pusht-schedule.json", MANIFEST, SIMULATOR, workers=1)
        self.assertEqual(len(loader.entries), 9139)
        self.assertEqual(sum(loader.frame_counts), 17021534)
        replay = episode_replayer(SIMULATOR, 112, True)
        result = replay(PushTRelease(MANIFEST), loader.entries[0], allow_one_ulp_replay_angle=True)
        self.assertEqual(result.rgb.shape, (99, 112, 112, 3))
        self.assertEqual(result.episode.golden_states.shape, (99, 10))
        self.assertEqual(result.episode.commands.shape, (98, 2))
        self.assertEqual(result.coverage.shape, result.rgb.shape[:3])
        self.assertTrue(np.all((result.coverage >= 0) & (result.coverage <= 1)))
        self.assertTrue(np.any((result.coverage > 0) & (result.coverage < 1)))
