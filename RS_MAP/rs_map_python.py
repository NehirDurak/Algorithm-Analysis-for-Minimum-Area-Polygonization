"""CS301 Q2.2 and Q5. Pure Python RS-MAP, adapted from Taranilla et al.
Approaching Minimum Area Polygonization (2011), sections 2 and 3.2.
Run directly for one example, or use --benchmark for Q5 (SciPy, Matplotlib).
Input: Q4 points in general position, with no three collinear.
"""
import csv
import json
import math
import random
import statistics
import sys
from pathlib import Path
from time import perf_counter_ns


def cross(a, b, q):
    return (b[0]-a[0])*(q[1]-a[1]) - (b[1]-a[1])*(q[0]-a[0])


def edges(p):
    return zip(p, p[1:] + p[:1])


def area(p):
    return abs(sum(a[0]*b[1] - a[1]*b[0] for a, b in edges(p))) / 2


def inside(a, b, c, r):
    # Triangle abc is counterclockwise.
    return cross(a,b,r) > 0 and cross(b,c,r) > 0 and cross(c,a,r) > 0


def initial_triangle(points, strategy, rng):
    if strategy >= 4:  # RT: choose an empty random triangle.
        for _ in range(len(points)):
            a, b, c = rng.sample(points, 3)
            if cross(a,b,c) < 0:
                b, c = c, b
            if not any(inside(a,b,c,r) for r in points):
                return [a,b,c]

    # RGT: a random anchor and its two nearest neighbours. Also the RT fallback.
    shuffled = rng.sample(points, len(points))
    a = shuffled[0]
    b, c = sorted(shuffled[1:], key=lambda p: math.dist(a,p))[:2]
    return [a,b,c] if cross(a,b,c) > 0 else [a,c,b]


def convex_hull(p):
    def chain(sequence):
        result = []
        for q in sequence:
            while len(result) >= 2 and cross(result[-2], result[-1], q) <= 0:
                result.pop()
            result.append(q)
        return result[:-1]

    ordered = sorted(p)
    return chain(ordered) + chain(reversed(ordered))


def keeps_hull_empty(hull_edges, remaining, q):
    # Only the triangles added along visible hull edges can contain new points.
    for a, b in hull_edges:
        if cross(a,b,q) < 0:
            for r in remaining:
                if r != q and inside(b,a,q,r):
                    return False
    return True


def intersects(a, b, c, d):
    # Proper crossing, assuming general position and distinct endpoints.
    return (cross(a,b,c)*cross(a,b,d) < 0 and
            cross(c,d,a)*cross(c,d,b) < 0)


def can_insert(boundary, j, q):
    u, v = boundary[j]
    for a, b in boundary:
        if u != a and u != b and intersects(u,q,a,b):
            return False
        if v != a and v != b and intersects(q,v,a,b):
            return False
    return True


def distance_squared(a, b, q):
    # Squared distance from q to the segment ab.
    dx, dy = b[0]-a[0], b[1]-a[1]
    x, y = q[0]-a[0], q[1]-a[1]
    dot = x*dx + y*dy
    length2 = dx*dx + dy*dy
    if dot <= 0:
        return x*x + y*y
    if dot >= length2:
        return (x-dx)**2 + (y-dy)**2
    return (dx*y - dy*x)**2 / length2


def build_polygon(points, strategy, rng):
    polygon = initial_triangle(points, strategy, rng)
    remaining = [q for q in points if q not in polygon]
    mode = {1:'GP', 2:'RP', 3:'GAr', 4:'GP', 5:'RP', 6:'GAr'}[strategy]

    while remaining:
        boundary = list(edges(polygon))
        hull_edges = list(edges(convex_hull(polygon)))
        if mode == 'RP':
            rng.shuffle(remaining)
        choice = None
        best_score = math.inf

        for q in remaining:
            if not keeps_hull_empty(hull_edges, remaining, q):
                continue
            if mode == 'GP':
                distance = min(distance_squared(a,b,q) for a,b in boundary)
                if distance >= best_score:
                    continue

            # Minimize twice the area added by this insertion.
            cost = best_score if mode == 'GAr' else math.inf
            position = None
            for j, (u,v) in enumerate(boundary):
                c = cross(u,v,q)
                if c < 0 and -c < cost and can_insert(boundary,j,q):
                    cost, position = -c, j
            if position is None:
                continue
            choice = (q, position)
            if mode == 'RP':
                break
            best_score = distance if mode == 'GP' else cost

        if choice is None:
            raise ValueError("No valid insertion. Check general position.")
        q, position = choice
        polygon.insert(position+1, q)
        remaining.remove(q)
    return polygon


def RS_MAP(points, seed=301, rounds=1, details=False):
    """Return the smallest polygon found across six strategies per round."""
    if len(points) < 3 or len(set(map(tuple, points))) != len(points) or rounds < 1:
        raise ValueError("Expected at least three distinct points and positive rounds.")
    rng = random.Random(seed)
    candidates = [build_polygon(points, s, rng)
                  for _ in range(rounds) for s in range(1,7)]
    winner = min(range(len(candidates)), key=lambda i: area(candidates[i]))
    best = candidates[winner]
    if details:
        index = {tuple(p): i for i,p in enumerate(points)}
        orders = [index[tuple(p)] for poly in candidates for p in poly]
        return best, winner, orders
    return best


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
    source = Path(__file__).resolve().parent.parent / "instances.json"
    data = json.loads(source.read_text())
    if "--benchmark" in sys.argv:
        out = source.parent / "q5_python_results"
        out.mkdir(exist_ok=True)
        analyze(benchmark(data, out), out)
    else:
        points = data["10"][0]
        polygon, winner, _ = RS_MAP(points, details=True)
        validate(points, polygon)
        print("Winning strategy:", "A" + str(winner+1))
        print("Area:", area(polygon))
        print("Polygon:", polygon)
