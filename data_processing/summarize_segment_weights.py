#!/usr/bin/env python3
"""Summarises eval_segment_weights.sh results: per circuit and configuration, scheduled
lcycles with T failures (mean, sd and range over the validation seeds), lcycles without
failures, circuit_stats' predicted depths, and planning time. Sorted by mean lcycles.

Usage: summarize_segment_weights.py OUT_DIR/results.csv [--circuit NAME]
"""

import argparse
import csv
import statistics
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("csv")
    ap.add_argument("--circuit", help="only this circuit")
    args = ap.parse_args()

    runs = defaultdict(dict)  # (circuit, config) -> seed -> row
    for row in csv.DictReader(open(args.csv)):
        if args.circuit and row["circuit"] != args.circuit:
            continue
        runs[(row["circuit"], row["config"])][row["seed"]] = row

    for circuit in sorted({c for c, _ in runs}):
        rows = []
        for (c, config), by_seed in runs.items():
            if c != circuit:
                continue
            lc = [int(r["lcycles"]) for s, r in by_seed.items() if s != "noF" and r["lcycles"]]
            if not lc:
                continue
            any_row = next(iter(by_seed.values()))
            no_f = by_seed.get("noF", {}).get("lcycles", "")
            rows.append((
                statistics.mean(lc),
                config,
                statistics.stdev(lc) if len(lc) > 1 else 0.0,
                min(lc),
                max(lc),
                len(lc),
                no_f,
                any_row["predicted_depth"],
                float(any_row["predicted_with_failures"] or "nan"),
                float(any_row["planning_s"] or "nan"),
            ))
        rows.sort()
        best = rows[0][0] if rows else 0
        print(f"\n{circuit}")
        print(f"  {'config':<20}{'lcycles mean':>13}{'sd':>7}{'min':>8}{'max':>8}{'n':>4}"
              f"{'vs best':>9}{'noF':>8}{'pred':>8}{'pred+F':>9}{'plan s':>8}")
        for mean, config, sd, lo, hi, n, no_f, pred, pred_f, plan in rows:
            print(f"  {config:<20}{mean:>13.1f}{sd:>7.1f}{lo:>8}{hi:>8}{n:>4}"
                  f"{100 * (mean / best - 1):>8.2f}%{no_f:>8}{pred:>8}{pred_f:>9.1f}{plan:>8.2f}")


if __name__ == "__main__":
    main()
