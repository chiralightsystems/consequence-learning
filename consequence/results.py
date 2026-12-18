"""Recalculate the manuscript's main results using only the standard library."""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median

from .config import load_json_object


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def push_summary(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["training"], int(row["step"]), row["condition"])].append(row)
    first = None
    for key, cases in groups.items():
        ids = {(r["episode"], r["com_id"], r["reset"], r["demo_commands"]) for r in cases}
        placements = Counter(r["com_id"] for r in cases)
        if (len(cases) != 150 or len(ids) != 150 or len(placements) != 15
                or set(placements.values()) != {10} or (first and first != ids)):
            raise ValueError(f"Inconsistent Push-T cohort for {key}")
        first = ids
        for r in cases:
            reached = r["first_reach"] != ""
            if reached != (float(r["peak_coverage"]) > .95):
                raise ValueError(f"Inconsistent coverage in episode {r['episode']}")
            if reached and not 1 <= int(r["first_reach"]) <= int(r["commands"]):
                raise ValueError("Invalid time to goal")
        hits = [sum(bool(r["first_reach"]) and int(r["first_reach"]) <= m * int(r["demo_commands"])
                    for r in cases) for m in (1, 2, 3, 6)]
        yield key, hits, sum(r["first_stop_status"] == "correct" for r in cases)


def timing(trials):
    # The first free decision is excluded once per trial. The hold and the
    # terminal observation are already separated in each recording.
    values = sorted(t for r in trials for t in r["actions_ns"][1:])
    rank = .95 * (len(values) - 1)
    i = int(rank)
    p95 = values[i] + (values[min(i + 1, len(values) - 1)] - values[i]) * (rank - i)
    return len(values), fmean(values) / 1e6, median(values) / 1e6, p95 / 1e6


def main():
    root = Path("results")
    print("Push-T       Step  Inputs             1x   2x   3x   6x   First STOP correct   (out of 150)")
    for (task, step, condition), hits, stops in push_summary(read_rows(root / "pusht.csv")):
        print(f"{task:11} {step:5}  {condition:16}", "".join(f"{n:5}" for n in hits), f"{stops:6}")
    cube = read_rows(root / "cube.csv")
    if len(cube) != 50 or {int(r["case"]) for r in cube} != set(range(50)):
        raise ValueError("Expected all 50 Cube starts")
    counts = [int(r["commands"]) for r in cube]
    successes = sum(float(r["final_goal_distance"]) < .04 and int(r["commands"]) <= 30 for r in cube)
    print(f"\nCube-Single   {successes}/50   Mean commands {fmean(counts):.2f}")
    print("\nBatch-one latency (ms)       Calls    Mean    P50    P95")
    for task in ("pusht-rgb", "pusht-kinematics", "cube"):
        n, mean, p50, p95 = timing(load_json_object(root / f"timing-{task}.json")["trials"])
        print(f"{task:27} {n:6}  {mean:6.2f} {p50:6.2f} {p95:6.2f}")


if __name__ == "__main__":
    main()
