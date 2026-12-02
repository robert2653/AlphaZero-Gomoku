#!/usr/bin/env python3
"""Summarizes a kb_bench CSV: mean time per build and setting, and paired
differences between settings and between builds.

Usage: python3 experiments/kb_summary.py <kb.csv>

The CSV comes from experiments/run.sh pool (columns: build, round, config, ms,
inference_ms, batches, batched_positions, collisions). Builds are timed in
turn, so the i-th row of one (build, config) and the i-th row of another were
measured close together; differences are paired on that index.
"""

import csv
import math
import statistics
import sys
from collections import defaultdict

# Two-sided 95% t quantiles by degrees of freedom; 1.96 beyond the table.
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
       7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179,
       13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101,
       19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064,
       25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
       40: 2.021, 60: 2.000, 120: 1.980}


def t95(df):
    if df in T95:
        return T95[df]
    for limit in sorted(T95):
        if df < limit:
            return T95[limit]
    return 1.96


def half_width(values):
    if len(values) < 2:
        return float("nan")
    return t95(len(values) - 1) * statistics.stdev(values) / math.sqrt(
        len(values))


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    times = defaultdict(list)
    collisions = defaultdict(list)
    mean_batch = defaultdict(list)
    builds, configs = [], []
    with open(sys.argv[1], newline="") as f:
        for row in csv.DictReader(f):
            key = (row["build"], row["config"])
            times[key].append(float(row["ms"]))
            collisions[key].append(float(row["collisions"]))
            mean_batch[key].append(float(row["batched_positions"]) /
                                   max(float(row["batches"]), 1.0))
            if row["build"] not in builds:
                builds.append(row["build"])
            if row["config"] not in configs:
                configs.append(row["config"])

    print("mean ms (95% CI half-width, runs)")
    print(f"{'config':20}" + "".join(f"{b:>22}" for b in builds))
    for config in configs:
        cells = []
        for build in builds:
            values = times.get((build, config))
            cells.append(
                f"{statistics.mean(values):9.1f} ±{half_width(values):5.1f}"
                f" ({len(values):2})" if values else "-")
        print(f"{config:20}" + "".join(f"{c:>22}" for c in cells))

    def paired(a, b):
        x, y = times.get(a), times.get(b)
        if not x or not y:
            return None
        n = min(len(x), len(y))
        diffs = [x[i] - y[i] for i in range(n)]
        mean = statistics.mean(diffs)
        reference = statistics.mean(y[:n])
        faster = sum(d < 0 for d in diffs)
        return (f"{mean:+7.2f} ±{half_width(diffs):5.2f} ms "
                f"({100 * mean / reference:+5.2f}%), first faster "
                f"{faster}/{n}")

    sizes = sorted({int(c.split("/")[1]) for c in configs
                    if c.startswith("sequential")})
    print("\nK threads batching K minus one thread batching K "
          "(same build; negative = threads faster)")
    for build in builds:
        for k in sizes:
            line = paired((build, f"workers {k}/{k}"),
                          (build, f"sequential 1/{k}"))
            if line:
                print(f"  {build:10} K={k:<3} {line}")

    timed = [c for c in configs if c.endswith("ms") and " t" in c]
    if timed:
        print("\nlonger batch timeout minus default, and minus one thread "
              "batching as many (same build)")
        for build in builds:
            for config in timed:
                plain = config.rsplit(" t", 1)[0]
                k = plain.split("/")[1]
                for other in (plain, f"sequential 1/{k}"):
                    line = paired((build, config), (build, other))
                    if line:
                        print(f"  {build:10} {config} - {other:16} {line}")

    print("\nbuild minus build, same setting (negative = first faster)")
    for i, first in enumerate(builds):
        for second in builds[i + 1:]:
            for config in configs:
                line = paired((first, config), (second, config))
                if line:
                    print(f"  {first} - {second:10} {config:18} {line}")

    print("\nmean positions per model call")
    for config in configs:
        cells = [f"{statistics.mean(mean_batch[(b, config)]):8.1f}"
                 if (b, config) in mean_batch else "       -"
                 for b in builds]
        print(f"  {config:22}" + "".join(cells))

    print("\nmean collisions per search")
    for config in configs:
        cells = [f"{statistics.mean(collisions[(b, config)]):8.1f}"
                 if (b, config) in collisions else "       -"
                 for b in builds]
        print(f"  {config:22}" + "".join(cells))


if __name__ == "__main__":
    main()
