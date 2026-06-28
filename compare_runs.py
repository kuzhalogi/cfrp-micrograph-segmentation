"""Compare the test_metrics.txt of two or more training runs side by side.

Intended for the loss ablation: train once with --loss ce and once with --loss
combined into different --out-dir folders, then line up the numbers (especially
the rare "Other" IoU) to quantify what Focal-Tversky buys you.

Run:
  python compare_runs.py runs/ablation_ce runs/resnet34_unet
  python compare_runs.py runs/ablation_ce runs/resnet34_unet --labels CE Combined

With exactly two runs, a Delta column (second minus first) is added.
"""

from __future__ import annotations

import argparse
import os


def read_metrics(run_dir: str) -> dict[str, float]:
    """Parse a `key=value` test_metrics.txt into {key: float}."""
    path = os.path.join(run_dir, "test_metrics.txt")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"no test_metrics.txt in '{run_dir}' (did the run finish?)")
    metrics: dict[str, float] = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or "=" not in line:
                continue
            key, val = line.split("=", 1)
            try:
                metrics[key.strip()] = float(val)
            except ValueError:
                pass  # skip non-numeric values
    return metrics


def main():
    cfg = parse_args()
    labels = cfg.labels or [os.path.basename(os.path.normpath(d)) for d in cfg.run_dirs]
    if len(labels) != len(cfg.run_dirs):
        raise SystemExit(f"--labels count ({len(labels)}) != number of runs ({len(cfg.run_dirs)})")

    runs = [read_metrics(d) for d in cfg.run_dirs]

    # Stable metric order: preserve first run's order, then append any extras.
    keys: list[str] = list(runs[0].keys())
    for r in runs[1:]:
        for k in r:
            if k not in keys:
                keys.append(k)

    show_delta = len(runs) == 2
    name_w = max([len("metric")] + [len(k) for k in keys])
    col_w = max(10, *(len(lbl) for lbl in labels))

    header = f"{'metric':<{name_w}}  " + "  ".join(f"{lbl:>{col_w}}" for lbl in labels)
    if show_delta:
        header += f"  {'Delta':>{col_w}}"
    print(header)
    print("-" * len(header))

    for k in keys:
        cells = []
        for r in runs:
            cells.append(f"{r[k]:>{col_w}.4f}" if k in r else f"{'-':>{col_w}}")
        row = f"{k:<{name_w}}  " + "  ".join(cells)
        if show_delta and k in runs[0] and k in runs[1]:
            d = runs[1][k] - runs[0][k]
            row += f"  {d:>+{col_w}.4f}"
        print(row)

    if show_delta:
        print(f"\n(Delta = '{labels[1]}' minus '{labels[0]}'; positive = second run is higher.)")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("run_dirs", nargs="+", help="run output dirs, each with a test_metrics.txt")
    p.add_argument("--labels", nargs="+", default=None,
                   help="column labels (default: folder names), one per run")
    return p.parse_args()


if __name__ == "__main__":
    main()
