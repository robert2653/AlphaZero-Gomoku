"""Summarizes the per-worker CSVs written by `search_stats ... balance-*`.

For every configuration with more than one worker, prints how evenly the
playouts and the busy time were split between the worker threads:

  playouts   per worker per search: mean, min-max over all searches, and the
             per-search max / mean and min / mean ratios (averaged, and the
             worst search)
  busy       a worker's selection + expansion + evaluation + backup time,
             as a fraction of the search's wall time
  tree       selection + expansion + backup only (the work a worker does on
             the tree itself, without the network call)

Usage: python3 experiments/balance_summary.py <workers.csv> [...]
"""

import csv
import statistics
import sys
from collections import defaultdict


def summarize(path):
    searches = defaultdict(list)  # (config, round) -> rows
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            searches[(row["config"], int(row["round"]))].append(row)

    by_config = defaultdict(list)
    for (config, _), rows in sorted(searches.items()):
        by_config[config].append(rows)

    for config, rounds in by_config.items():
        workers = len(rounds[0])
        if workers < 2:
            continue
        playouts, ratio_max, ratio_min, cv = [], [], [], []
        busy_frac, min_busy_frac, tree_ms, eval_ms, walls = [], [], [], [], []
        for rows in rounds:
            p = [int(r["playouts"]) for r in rows]
            mean = statistics.mean(p)
            playouts += p
            ratio_max.append(max(p) / mean)
            ratio_min.append(min(p) / mean)
            cv.append(statistics.pstdev(p) / mean)
            wall = float(rows[0]["ms"])
            walls.append(wall)
            fracs = []
            for r in rows:
                tree = (float(r["selection_ms"]) + float(r["expansion_ms"])
                        + float(r["backup_ms"]))
                ev = float(r["evaluation_ms"])
                tree_ms.append(tree)
                eval_ms.append(ev)
                fracs.append((tree + ev) / wall)
            busy_frac += fracs
            min_busy_frac.append(min(fracs))

        print(f"\n{path}: {config}, {workers} workers, {len(rounds)} searches,"
              f" wall {statistics.mean(walls):.1f} ms")
        print(f"  playouts per worker: mean {statistics.mean(playouts):.2f},"
              f" min-max {min(playouts)}-{max(playouts)}")
        print(f"  per search max/mean: mean {statistics.mean(ratio_max):.3f},"
              f" worst {max(ratio_max):.3f};"
              f" min/mean: mean {statistics.mean(ratio_min):.3f},"
              f" worst {min(ratio_min):.3f};"
              f" coefficient of variation {statistics.mean(cv):.3f}")
        print(f"  busy / wall per worker: mean {statistics.mean(busy_frac):.3f},"
              f" min {min(busy_frac):.3f}"
              f" (per search lowest worker, mean {statistics.mean(min_busy_frac):.3f})")
        print(f"  tree work per worker: mean {statistics.mean(tree_ms):.2f} ms,"
              f" min-max {min(tree_ms):.2f}-{max(tree_ms):.2f};"
              f" in the network call: mean {statistics.mean(eval_ms):.1f} ms,"
              f" min-max {min(eval_ms):.1f}-{max(eval_ms):.1f}")


for arg in sys.argv[1:]:
    summarize(arg)
