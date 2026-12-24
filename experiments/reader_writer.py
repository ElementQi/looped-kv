"""Recompute the writer-by-reader loss matrix and document switches."""

import argparse
import csv
from pathlib import Path

import numpy as np

PANEL = Path(__file__).with_suffix(".csv")
COLUMNS = ("native_v1", "native_v3", "v1_v1", "v1_v3", "v3_v1", "v3_v3")


def report(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("Empty loss panel")
    for model in dict.fromkeys(row["model"] for row in rows):
        group = [row for row in rows if row["model"] == model]
        if len(group) != len({row["document"] for row in group}):
            raise ValueError("Duplicate document")
        loss = np.array([[float(row[c]) for c in COLUMNS] for row in group])
        if not np.isfinite(loss).all() or loss.min() < 0:
            raise ValueError("Invalid loss")
        print(f"{model} ({len(group)} documents, nats per target)")
        print("writer  V1 reader  V3 reader")
        for writer, (a, b) in zip(
            ("native", "V1", "V3"), loss.mean(axis=0).reshape(3, 2), strict=True
        ):
            print(f"{writer:6}  {a:9.3f}  {b:9.3f}")
        native = loss[:, 0] - loss[:, 1]
        own = loss[:, 2] - loss[:, 5]
        print("V1 to V3", ((native < 0) & (own > 0)).sum())
        print("V3 to V1", ((native > 0) & (own < 0)).sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", default=PANEL)
    report(parser.parse_args().path)
