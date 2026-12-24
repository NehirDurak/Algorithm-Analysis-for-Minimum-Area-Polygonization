"""Section 6. Which polygons can RS-MAP construct at all?
Run python3 reachability.py [instances.json] after quality.py. Outputs go in q6_results.

RS-MAP's random choices can give any empty starting triangle (RT samples every
triple, in every vertex order) and any feasible point at each step (A2 and A5 pick
one uniformly). The edge for that point is then fixed: the eligible edge with the
least added area, the first in boundary order on ties, as in both implementations.
A1, A3, A4 and A6 make the same edge choice for the point they pick. Enumerating
every such construction gives every polygon RS-MAP can return, for any seed and any
number of rounds. As a check of this model, all six candidates that each
implementation builds for the seeds used in quality.py must be among them.
Takes about a minute.
"""
import ast
import csv
import json
import math
import statistics
import sys
from itertools import combinations

from performance import validate
from quality import OUT, ROOT, SIZES, Area, QualityInstances, RS_MAP_CPP, RS_MAP_PY
from rs_map_python import can_insert, convex_hull, cross, edges, inside, keeps_hull_empty


def Canonical(polygon):
    k = polygon.index(min(polygon))
    return tuple(polygon[k:] + polygon[:k])


def ConstructiblePolygons(points):
    points = [tuple(p) for p in points]
    stack, seen, final = [], set(), set()
    for a, b, c in combinations(points, 3):
        if cross(a, b, c) < 0:
            b, c = c, b
        if not any(inside(a, b, c, r) for r in points):
            stack += [[a, b, c], [b, c, a], [c, a, b]]
    while stack:
        polygon = stack.pop()
        if tuple(polygon) in seen:
            continue
        seen.add(tuple(polygon))
        remaining = [q for q in points if q not in polygon]
        if not remaining:
            final.add(Canonical(polygon))
            continue
        hull_edges = list(edges(convex_hull(polygon)))
        boundary = list(edges(polygon))
        for q in remaining:
            if not keeps_hull_empty(hull_edges, remaining, q):
                continue
            cost, position = math.inf, None
            for j, (u, v) in enumerate(boundary):
                c = cross(u, v, q)
                if c < 0 and -c < cost and can_insert(boundary, j, q):
                    cost, position = -c, j
            if position is not None:
                stack.append(polygon[:position + 1] + [q] + polygon[position + 1:])
    return final


def main(jobs):
    with (OUT / "ground_truth.csv").open(newline="") as f:
        truth = {(int(r["n"]), int(r["instance_1_based"])): r for r in csv.DictReader(f)}
    rows = []
    for n, index, _, points in jobs:
        g = truth[(n, index)]
        optimum = float(g["optimal_area"])
        polygons = ConstructiblePolygons(points)
        if len(polygons) > int(g["simple_polygonizations"]):
            raise ValueError(f"More constructible than simple polygons (n={n}, instance {index})")
        seed = 301 + 100000*n + index  # Same rule as quality.py and the Q5 benchmark.
        for implementation in (RS_MAP_CPP, RS_MAP_PY):
            _, _, orders = implementation(points, seed, details=True)
            for r in range(6):
                candidate = Canonical([tuple(points[i]) for i in orders[r*n:(r+1)*n]])
                if candidate not in polygons:
                    raise ValueError(f"An RS-MAP candidate is missing from the enumeration "
                                     f"(n={n}, instance {index})")
        best = min(polygons, key=lambda p: Area(list(p)))
        validate([tuple(p) for p in points], list(best))
        optimal = Canonical([tuple(points[i]) for i in ast.literal_eval(g["vertex_indices_0_based"])])
        rows.append([n, index, len(polygons), int(g["simple_polygonizations"]),
                     len(polygons) / int(g["simple_polygonizations"]), optimal in polygons,
                     Area(list(best)), Area(list(best)) / optimum])

    with (OUT / "reachability.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["n", "instance_1_based", "constructible_polygons", "simple_polygonizations",
                         "constructible_share", "optimum_constructible",
                         "best_constructible_area", "best_constructible_ratio"])
        writer.writerows(rows)
    with (OUT / "reachability_summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["n", "N", "optimum_constructible", "mean_best_ratio", "max_best_ratio",
                         "mean_constructible_share"])
        for n in SIZES:
            group = [r for r in rows if r[0] == n]
            writer.writerow([n, len(group), sum(r[5] for r in group),
                             statistics.mean(r[7] for r in group), max(r[7] for r in group),
                             statistics.mean(r[4] for r in group)])
            print(f"n={n:2}  optimum constructible in {sum(r[5] for r in group):2}/{len(group)}  "
                  f"best constructible / optimum: mean {statistics.mean(r[7] for r in group):.4f}, "
                  f"max {max(r[7] for r in group):.4f}  "
                  f"constructible share {statistics.mean(r[4] for r in group):.2f}", flush=True)


if __name__ == "__main__":
    source = sys.argv[1] if len(sys.argv) > 1 else ROOT / "instances.json"
    with open(source) as f:
        main(QualityInstances(json.load(f)))
