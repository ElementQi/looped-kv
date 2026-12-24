"""Recompute the paired option-accuracy differences in Figure 1b."""

import argparse
import csv
from pathlib import Path

import numpy as np

PANEL = Path(__file__).with_suffix(".csv")
SIZES = ("1.4B", "2.6B")
REGIMES = ("native", "own")


def load_counts(path: Path, second: Path | None = None) -> tuple[list[int], np.ndarray]:
    """Read correct rotations per question. Both 1222 conditions agree exactly."""
    with path.open() as file:
        rows = list(csv.DictReader(file))
    ids = [int(row["question_id"]) for row in rows]
    if len(ids) != 1280 or len(set(ids)) != len(ids):
        raise ValueError("Expected all 1,280 questions exactly once")
    if second is not None:
        with second.open() as file:
            other = list(csv.DictReader(file))
        if ids != [int(row["question_id"]) for row in other]:
            raise ValueError("Results must use the same question order")
        rows = [left | right for left, right in zip(rows, other, strict=True)]
    columns = ("native_1133", "own_1133", "both_1222")
    counts = np.array(
        [[[int(row[f"{size}_{col}"]) for col in columns] for size in SIZES] for row in rows]
    )
    if counts.min() < 0 or counts.max() > 10:
        raise ValueError("Each question has ten rotations")
    return ids, counts


def paired_intervals(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bootstrap whole questions with the original correction for 24 contrasts."""
    # Each additional correct rotation contributes ten percentage points.
    differences = (counts[:, :, :2] - counts[:, :, 2:]) * 10
    n = len(counts)
    rng = np.random.default_rng(20261221)
    samples = np.empty((50_000, 2, 2))
    for start in range(0, len(samples), 100):
        indices = rng.integers(n, size=(100, n))
        weights = np.stack([np.bincount(row, minlength=n) for row in indices])
        samples[start : start + 100] = (weights @ differences.reshape(n, 4)).reshape(
            -1, 2, 2
        ) / n
    tail = 0.05 / (2 * 24)
    low, high = np.quantile(samples, [tail, 1 - tail], axis=0)
    return differences.mean(axis=0), low, high


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", default=PANEL)
    parser.add_argument("second", type=Path, nargs="?", help="Optional second model CSV")
    args = parser.parse_args()
    _, counts = load_counts(args.path, args.second)
    mean, low, high = paired_intervals(counts)
    print("1133 minus 1222 in percentage points (simultaneous 95% intervals)")
    for i, size in enumerate(SIZES):
        for j, regime in enumerate(REGIMES):
            print(
                f"Ouro-{size}  {regime:6}  {mean[i, j]:+5.2f}  [{low[i, j]:+.2f}, {high[i, j]:+.2f}]"
            )


if __name__ == "__main__":
    main()
