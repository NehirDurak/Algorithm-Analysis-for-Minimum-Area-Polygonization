"""Generate reproducible MAP inputs. Run with python3 samplegeneration.py."""

import json
import random
from itertools import combinations
from pathlib import Path

INPUT_SIZES = (10, 20, 40, 80, 100, 120, 160, 200, 300, 400, 600)
N = 32  # Number of independent samples per input size
SEED = 42
OUTPUT = Path(__file__).with_name("instances.json")


def IsCollinear(a, b, p):
    """Return True when the three points lie on the same line."""
    return ((b[0] - a[0]) * (p[1] - a[1]) ==
            (b[1] - a[1]) * (p[0] - a[0]))


def GenerateInstance(n, rng=None):
    """Return n distinct integer points with no three collinear."""
    if not isinstance(n, int) or not 3 <= n <= max(INPUT_SIZES):
        raise ValueError(f"This experiment supports 3 to {max(INPUT_SIZES)} points.")
    if rng is None:
        rng = random

    points = []
    while len(points) < n:
        p = (rng.randint(0, 9999), rng.randint(0, 9999))
        if p in points:
            continue
        if any(IsCollinear(a, b, p) for a, b in combinations(points, 2)):
            continue
        points.append(p)
    return points


def main():
    rng = random.Random(SEED)
    samples = {}
    for n in INPUT_SIZES:
        samples[str(n)] = [GenerateInstance(n, rng) for _ in range(N)]
        print(f"Generated {N} instances of size {n}")

    # Example: samples["40"][0] is the first 40-point instance.
    with OUTPUT.open("w", encoding="utf-8") as out:
        json.dump(samples, out)
    print(f"Saved {N * len(INPUT_SIZES)} instances to {OUTPUT}")


if __name__ == "__main__":
    main()
