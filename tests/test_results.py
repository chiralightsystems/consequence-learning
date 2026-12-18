import unittest
from pathlib import Path

from consequence.config import load_json_object
from consequence.results import read_rows, push_summary, timing


class PaperResults(unittest.TestCase):
    def test_matched_starts(self):
        report = {k: (hits, stops) for k, hits, stops in push_summary(read_rows(Path("results/pusht.csv")))}
        self.assertEqual(len(report), 8)
        self.assertEqual(report["command", 5120, "clean"], ([2, 20, 28, 50], 46))
        self.assertEqual(report["rgb", 8192, "clean"], ([50, 135, 141, 144], 132))
        self.assertEqual(report["kinematics", 5120, "clean"], ([40, 133, 148, 150], 117))
        self.assertEqual(report["rgb", 5120, "clean"][0][-1], 137)
        self.assertEqual(report["kinematics", 5120, "processed_noise"][0][-1], 149)

    def test_cube(self):
        rows = read_rows(Path("results/cube.csv"))
        self.assertEqual(len(rows), 50)
        self.assertEqual(sum(int(r["commands"]) for r in rows), 858)
        self.assertTrue(all(float(r["final_goal_distance"]) < .04 for r in rows))

    def test_timing(self):
        for task, count, median in (("pusht-rgb", 26543, 5.65),
                                    ("pusht-kinematics", 25889, 5.48), ("cube", 808, 6.59)):
            trials = load_json_object(Path(f"results/timing-{task}.json"))["trials"]
            n, _, p50, _ = timing(trials)
            self.assertEqual((n, round(p50, 2)), (count, median))
