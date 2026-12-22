"""Q5. Run python3 performance.py [instances.json] with scipy and matplotlib.
The input defaults to instances.json beside this script. Outputs go in q5_results.
"""
import csv
import json
import math
import random
import statistics
import sys
from pathlib import Path
from time import perf_counter_ns

from rs_map import RS_MAP


def validate(points, polygon):
    """Independent check for Q4 inputs, outside the timed region."""
    if sorted(points) != sorted(polygon):
        raise ValueError("Vertex mismatch")
    edges = list(zip(polygon, polygon[1:] + polygon[:1]))
    if sum(a[0]*b[1] - a[1]*b[0] for a, b in edges) <= 0:
        raise ValueError("Expected positive signed area")
    # Parametric segment test, skipping adjacent edges.
    for i, (a, b) in enumerate(edges):
        dx, dy = b[0]-a[0], b[1]-a[1]
        for j in range(i+2, len(edges)):
            if i == 0 and j == len(edges)-1:
                continue
            c, d = edges[j]
            ex, ey = d[0]-c[0], d[1]-c[1]
            det = dx*ey - dy*ex
            if not det:
                continue
            x, y = c[0]-a[0], c[1]-a[1]
            if 0 < (x*ey-y*ex)/det < 1 and 0 < (x*dy-y*dx)/det < 1:
                raise ValueError("Self-intersection")


def benchmark(data, out):
    jobs = []
    times = {}
    for key, group in data.items():
        n = int(key)
        times[n] = []
        if len(group) < 2:
            raise ValueError("Need multiple instances per size")
        for index, points in enumerate(group, 1):
            if len(points) != n:
                raise ValueError(f"Incorrect size for {key}, instance {index}")
            jobs.append((n, index, points))
    random.Random(301).shuffle(jobs)  # Interleave sizes to reduce time-order effects.
    for _ in range(3):
        RS_MAP(data[min(data, key=int)][0])  # Untimed warm-up

    with (out / "timings.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["n", "instance_1_based", "time_ms", "seed", "strategy", "area", "vertex_indices_0_based"])
        for n, index, points in jobs:
            seed = 301 + 100000*n + index
            start = perf_counter_ns()
            polygon, winner, orders = RS_MAP(points, seed, details=True)
            elapsed = (perf_counter_ns() - start) / 1_000_000
            validate(points, polygon)
            times[n].append(elapsed)
            area = sum(a[0]*b[1]-a[1]*b[0] for a,b in zip(polygon, polygon[1:]+polygon[:1])) / 2
            writer.writerow([n, index, elapsed, seed, f"A{winner%6+1}", area, orders[winner*n:(winner+1)*n]])
    return times


def analyze(times, out):
    from scipy.stats import t, linregress
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sizes = sorted(times)
    means, margins = [], []
    with (out / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["n", "N", "mean_ms", "sd_ms", "se_ms", "t_critical",
                         "margin_ms", "lower95_ms", "upper95_ms", "b/a", "narrow"])
        for n in sizes:
            values = times[n]
            N = len(values)
            a = statistics.mean(values)
            sd = statistics.stdev(values)
            se = sd / math.sqrt(N)
            critical = t.ppf(0.975, N-1)
            b = critical * se
            narrow = b/a < 0.1
            writer.writerow([n, N, a, sd, se, critical, b, a-b, a+b, b/a, narrow])
            status = "OK" if narrow else "More independent instances needed"
            print(f"{n:3} N={N} mean={a:.5f} ms  95% CI [{a-b:.5f}, {a+b:.5f}]  b/a={b/a:.4f}  {status}")
            means.append(a)
            margins.append(b)

    x = [math.log2(n) for n in sizes]
    y = [math.log2(m) for m in means]
    fit = linregress(x, y)
    p, intercept = fit.slope, fit.intercept
    equation = (f"log2(T_ms) = {p:.6f} log2(n) {intercept:+.6f}\n"
                f"T_ms = {2**intercept:.8g} n^{p:.6f}\n"
                f"R-squared (log scale) = {fit.rvalue**2:.6f}\n")
    print(equation)
    (out / "fit.txt").write_text(equation)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    left.errorbar(sizes, means, yerr=margins, fmt="o-", capsize=4, color="#00756a")
    left.set(title="Mean runtime with 95% confidence intervals",
             xlabel="Number of points", ylabel="Time (ms)")
    right.scatter(x, y, color="#00756a", zorder=3)
    right.plot(x, [p*z + intercept for z in x], color="#293959",
               label=f"Slope = {p:.3f}   |   R² = {fit.rvalue**2:.4f}")
    right.set(title="Log-log fit of mean runtime", xlabel="log₂(points)", ylabel="log₂(time in ms)")
    right.legend()
    for ax in (left, right):
        ax.grid(alpha=0.2)
    fig.savefig(out / "performance.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("instances.json")
    out = Path(__file__).resolve().parent / "q5_results"
    out.mkdir(exist_ok=True)
    analyze(benchmark(json.loads(source.read_text()), out), out)
