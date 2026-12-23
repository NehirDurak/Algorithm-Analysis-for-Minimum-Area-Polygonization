"""Section 6. Solution quality against brute force ground truth.
Run python3 quality.py [instances.json] with scipy and matplotlib. Outputs go in q6_results.

For each n in SIZES we take the first n points of the 32 instances of the smallest
stored size >= n (size 10 for n <= 10, size 20 for n = 11, 12). The generator
checks each new point only against earlier ones, so such a prefix is distributed
exactly like an instance generated with size n.

The first run takes about 40 minutes, almost all of it brute force at n = 12.
Ground truth is kept in ground_truth.csv and reused after a consistency check,
so adding a size only computes the new rows. Brute force times are single,
unrepeated measurements. They show growth only, unlike the Q5 benchmark.
"""
import ast
import csv
import json
import math
import statistics
import sys
from pathlib import Path
from time import perf_counter_ns

from brute_force import BruteForceMAP, TwiceSignedArea
from heuristic import GreedyInsertionMAP
from performance import validate

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "RS_MAP"))
from rs_map import RS_MAP as RS_MAP_CPP  # noqa: E402
from rs_map_python import RS_MAP as RS_MAP_PY  # noqa: E402

SIZES = range(5, 13)  # n = 13 would take about 13 minutes per instance.
OUT = ROOT / "q6_results"
ALGORITHMS = ("greedy", "rsmap_cpp", "rsmap_python")
LABELS = {"greedy": "Greedy insertion", "rsmap_cpp": "RS-MAP (C++)",
          "rsmap_python": "RS-MAP (Python)"}


def Area(polygon):
    return abs(TwiceSignedArea(polygon)) / 2


def Order(points, polygon):
    index = {tuple(p): i for i, p in enumerate(points)}
    return [index[tuple(p)] for p in polygon]


def QualityInstances(data):
    stored = sorted(map(int, data))
    jobs = []
    for n in SIZES:
        source = min((s for s in stored if s >= n), default=None)
        if source is None:
            raise ValueError(f"No stored instances with at least {n} points")
        for index, points in enumerate(data[str(source)], 1):
            jobs.append((n, index, source, points[:n]))
    return jobs


def GroundTruth(jobs):
    path = OUT / "ground_truth.csv"
    fields = ["n", "instance_1_based", "source_size", "simple_polygonizations",
              "optimal_area", "brute_force_ms", "vertex_indices_0_based"]
    known = {}
    if path.exists():
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                known[(int(row["n"]), int(row["instance_1_based"]))] = row

    rows, optimal = [], {}
    for n, index, source, points in jobs:
        row = known.get((n, index))
        if row is None:
            start = perf_counter_ns()
            polygon, area, simple = BruteForceMAP(points)
            elapsed = (perf_counter_ns() - start) / 1_000_000
            row = {"n": n, "instance_1_based": index, "source_size": source,
                   "simple_polygonizations": simple, "optimal_area": area,
                   "brute_force_ms": elapsed,
                   "vertex_indices_0_based": Order(points, polygon)}
            print(f"n={n:2} instance {index:2}: optimum {area} among "
                  f"{simple} simple polygons, {elapsed / 1000:.1f} s", flush=True)
        else:
            order = ast.literal_eval(row["vertex_indices_0_based"])
            polygon = [points[i] for i in order]
            if (int(row["source_size"]) != source or
                    Area(polygon) != float(row["optimal_area"])):
                raise ValueError(f"{path} does not match the instances "
                                 f"(n={n}, instance {index}). Delete it to recompute.")
        validate(points, polygon)
        rows.append(row)
        optimal[(n, index)] = float(row["optimal_area"])
        if (n, index) not in known:
            known[(n, index)] = row
            with path.open("w", newline="") as f:  # Save progress after each row.
                writer = csv.DictWriter(f, fields)
                writer.writeheader()
                writer.writerows(sorted(known.values(), key=lambda r: (
                    int(r["n"]), int(r["instance_1_based"]))))

    with (OUT / "ground_truth_summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["n", "N", "mean_simple_polygonizations", "min", "max",
                         "mean_brute_force_ms"])
        for n in SIZES:
            group = [r for r in rows if int(r["n"]) == n]
            counts = [int(r["simple_polygonizations"]) for r in group]
            writer.writerow([n, len(group), statistics.mean(counts), min(counts), max(counts),
                             statistics.mean(float(r["brute_force_ms"]) for r in group)])
    return optimal


def Heuristics(jobs, optimal):
    ratios = {(n, a): [] for n in SIZES for a in ALGORITHMS}
    with (OUT / "quality.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["n", "instance_1_based", "seed", "optimal_area",
                         "greedy_area", "greedy_ratio",
                         "rsmap_cpp_area", "rsmap_cpp_ratio", "rsmap_cpp_strategy",
                         "rsmap_python_area", "rsmap_python_ratio", "rsmap_python_strategy"])
        for n, index, _, points in jobs:
            seed = 301 + 100000*n + index  # Same rule as the Q5 benchmark.
            best = optimal[(n, index)]
            greedy = GreedyInsertionMAP(points)
            cpp, cpp_winner, _ = RS_MAP_CPP(points, seed, details=True)
            py, py_winner, _ = RS_MAP_PY(points, seed, details=True)
            row = [n, index, seed, best]
            for name, polygon, winner in (("greedy", greedy, None),
                                          ("rsmap_cpp", cpp, cpp_winner),
                                          ("rsmap_python", py, py_winner)):
                validate(points, polygon)
                area = Area(polygon)
                if area < best:
                    raise ValueError(f"{name} beat the brute force optimum "
                                     f"(n={n}, instance {index})")
                ratios[(n, name)].append(area / best)
                row += [area, area / best]
                if winner is not None:
                    row.append(f"A{winner % 6 + 1}")
            writer.writerow(row)
    return ratios


def Analyze(ratios):
    from scipy.stats import t
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary = {}
    with (OUT / "quality_summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["n", "algorithm", "N", "mean_ratio", "sd", "se", "t_critical",
                         "margin", "lower95", "upper95", "median_ratio", "max_ratio",
                         "optimal_found", "optimal_percent"])
        for n in SIZES:
            for name in ALGORITHMS:
                values = ratios[(n, name)]
                N = len(values)
                mean = statistics.mean(values)
                sd = statistics.stdev(values)
                se = sd / math.sqrt(N)
                critical = t.ppf(0.975, N-1)
                margin = critical * se
                hits = sum(v == 1 for v in values)
                summary[(n, name)] = (mean, margin, 100 * hits / N)
                writer.writerow([n, name, N, mean, sd, se, critical, margin,
                                 mean - margin, mean + margin, statistics.median(values),
                                 max(values), hits, 100 * hits / N])
            print(f"n={n:2}  " + "  ".join(
                f"{LABELS[a]} {summary[(n, a)][0]:.4f} ± {summary[(n, a)][1]:.4f} "
                f"({summary[(n, a)][2]:.0f}% optimal)" for a in ALGORITHMS))

    # Colorblind-safe palette. Markers also differ, so colour is never the only cue.
    colors = {"greedy": "#257de0", "rsmap_cpp": "#f47230", "rsmap_python": "#00b894"}
    markers = {"greedy": "o", "rsmap_cpp": "s", "rsmap_python": "^"}
    dodge = {"greedy": -0.12, "rsmap_cpp": 0, "rsmap_python": 0.12}
    ink, muted = "#191919", "#666666"
    sizes = list(SIZES)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    left.axhline(1, color=muted, linewidth=1, linestyle="--")
    for name in ALGORITHMS:
        x = [n + dodge[name] for n in sizes]
        means = [summary[(n, name)][0] for n in sizes]
        left.errorbar(x, means, yerr=[summary[(n, name)][1] for n in sizes],
                      color=colors[name], marker=markers[name], markersize=6,
                      linewidth=2, capsize=3, label=LABELS[name])
        right.plot(sizes, [summary[(n, name)][2] for n in sizes], color=colors[name],
                   marker=markers[name], markersize=6, linewidth=2)
    left.set(title="Mean area ratio to the optimum, 95% CI",
             xlabel="Number of points", ylabel="Heuristic area / optimal area")
    right.set(title="Instances solved optimally", xlabel="Number of points",
              ylabel="Share of instances (%)", ylim=(-3, 103))
    fig.legend(loc="outside upper center", ncols=3, frameon=False, labelcolor=ink)
    for ax in (left, right):
        ax.set_xticks(sizes)
        ax.grid(alpha=0.2)
        ax.title.set_color(ink)
        ax.xaxis.label.set_color(muted)
        ax.yaxis.label.set_color(muted)
        ax.tick_params(colors=muted)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.savefig(OUT / "quality.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "instances.json"
    OUT.mkdir(exist_ok=True)
    jobs = QualityInstances(json.loads(source.read_text()))
    Analyze(Heuristics(jobs, GroundTruth(jobs)))
