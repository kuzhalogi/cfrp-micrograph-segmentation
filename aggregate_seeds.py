"""Aggregate held-out test metrics across seeds for each loss arm (mean +/- std).

Makes the loss ablation (PROJECT_GUIDE.md §6a) statistically solid: instead of a
single seed, report the mean and spread of each metric over N seeds per arm, plus
the delta of the means. If |delta| is smaller than the spread, the difference is
within noise.

Run:
  python aggregate_seeds.py \
    --ce       runs/ablation_ce   runs/sweep/ce_seed123       runs/sweep/ce_seed2024 \
    --combined runs/resnet34_unet runs/sweep/combined_seed123 runs/sweep/combined_seed2024
"""

from __future__ import annotations

import argparse
import statistics

from compare_runs import read_metrics  # reuse the test_metrics.txt parser


def summarize(run_dirs: list[str]) -> dict[str, tuple[float, float, int]]:
    """{metric: (mean, population_std, n)} over the given run dirs."""
    per_run = [read_metrics(d) for d in run_dirs]
    keys: list[str] = list(per_run[0].keys())
    out: dict[str, tuple[float, float, int]] = {}
    for k in keys:
        vals = [m[k] for m in per_run if k in m]
        mean = statistics.fmean(vals)
        std = statistics.pstdev(vals) if len(vals) > 1 else 0.0
        out[k] = (mean, std, len(vals))
    return out


def main():
    cfg = parse_args()
    ce = summarize(cfg.ce)
    comb = summarize(cfg.combined)
    keys = list(ce.keys())

    print(f"CE arm       ({len(cfg.ce)} seeds): {cfg.ce}")
    print(f"Combined arm ({len(cfg.combined)} seeds): {cfg.combined}\n")

    name_w = max([len("metric")] + [len(k) for k in keys])
    header = (f"{'metric':<{name_w}}  {'CE (mean +/- std)':>20}  "
              f"{'Combined (mean +/- std)':>24}  {'Delta(means)':>13}")
    print(header)
    print("-" * len(header))

    for k in keys:
        cm, cs, _ = ce[k]
        mm, ms, _ = comb.get(k, (float("nan"), 0.0, 0))
        delta = mm - cm
        print(f"{k:<{name_w}}  {cm:>10.4f} +/- {cs:.4f}  "
              f"{mm:>10.4f} +/- {ms:.4f}  {delta:>+13.4f}")

    print("\n(Delta = combined mean - CE mean. If |Delta| < the std spread, the "
          "difference is within seed-to-seed noise.)")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ce", nargs="+", required=True,
                   help="run dirs for the CE-only arm (one per seed)")
    p.add_argument("--combined", nargs="+", required=True,
                   help="run dirs for the combined-loss arm (one per seed)")
    return p.parse_args()


if __name__ == "__main__":
    main()
