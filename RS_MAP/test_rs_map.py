"""CS301 Section 7. Functional testing of the RS-MAP implementations.

Black box tests (Deck 10, p. 6) check the output against the requirements:
the result is a simple polygon that uses every input point exactly once.
They use extreme inputs and combinations of equivalence classes.
White box tests (Deck 10, p. 7) target statements and decisions that the
black box tests did not reach. Coverage is measured with coverage.py for
the Python version and with gcov for the C++ version.

Run from this folder:  python3 test_rs_map.py
"""
import math
import random
import unittest
from itertools import combinations, permutations

import rs_map_python as py_impl

IMPLEMENTATIONS = {"Python": py_impl.RS_MAP}
try:
    import rs_map as cpp_impl  # Compiles rs_map.cpp on first import.
    IMPLEMENTATIONS["C++"] = cpp_impl.RS_MAP
except Exception as error:  # No compiler: test the Python version only.
    print("C++ version not tested:", error)


# ---------------------------------------------------------------------------
# Independent oracle. Written separately from the code under test.
# ---------------------------------------------------------------------------
def direction(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1]) - (c[0]-a[0])*(b[1]-a[1])


def on_segment(a, b, c):
    return (min(a[0], b[0]) <= c[0] <= max(a[0], b[0]) and
            min(a[1], b[1]) <= c[1] <= max(a[1], b[1]))


def segments_intersect(p1, p2, p3, p4):
    """TwoSegmentsIntersect from the lectures. Touching counts."""
    d1, d2 = direction(p3, p4, p1), direction(p3, p4, p2)
    d3, d4 = direction(p1, p2, p3), direction(p1, p2, p4)
    if ((d1 > 0 > d2 or d1 < 0 < d2) and (d3 > 0 > d4 or d3 < 0 < d4)):
        return True
    return ((d1 == 0 and on_segment(p3, p4, p1)) or
            (d2 == 0 and on_segment(p3, p4, p2)) or
            (d3 == 0 and on_segment(p1, p2, p3)) or
            (d4 == 0 and on_segment(p1, p2, p4)))


def is_simple(poly):
    n = len(poly)
    for i in range(n):
        a, b, c = poly[i-1], poly[i], poly[(i+1) % n]
        # Neighbouring edges may only share b. They must not fold back.
        if direction(a, b, c) == 0 and (a[0]-b[0])*(c[0]-b[0]) + (a[1]-b[1])*(c[1]-b[1]) > 0:
            return False
    for i in range(n):
        for j in range(i+2, n):
            if i == 0 and j == n-1:
                continue
            if segments_intersect(poly[i], poly[i+1], poly[j], poly[(j+1) % n]):
                return False
    return True


def area(poly):
    n = len(poly)
    return abs(sum(poly[i][0]*poly[(i+1) % n][1] - poly[(i+1) % n][0]*poly[i][1]
                   for i in range(n))) / 2


def hull_area(points):
    pts = sorted(set(points))
    def half(seq):
        h = []
        for p in seq:
            while len(h) >= 2 and direction(h[-2], h[-1], p) <= 0:
                h.pop()
            h.append(p)
        return h[:-1]
    return area(half(pts) + half(pts[::-1]))


def brute_force_minimum(points):
    first, rest = points[0], points[1:]
    best = math.inf
    for order in permutations(rest):
        poly = [first, *order]
        if len(poly) > 3 and order[0] > order[-1]:
            continue  # Reversed copy.
        if is_simple(poly):
            best = min(best, area(poly))
    return best


def check_polygon(test, points, poly):
    """The requirements: same points, each once, simple polygon."""
    test.assertEqual(sorted(map(tuple, points)), sorted(map(tuple, poly)),
                     "Output must use every input point exactly once")
    test.assertTrue(is_simple([tuple(p) for p in poly]), "Output must be simple")
    test.assertGreater(area(poly), 0)
    test.assertLessEqual(area(poly), hull_area([tuple(p) for p in points]))


# ---------------------------------------------------------------------------
# Input generators, one per equivalence class of point configurations.
# All of them keep the precondition: distinct points, no three collinear.
# ---------------------------------------------------------------------------
def no_collinear(points, p):
    return all(direction(a, b, p) != 0 for a, b in combinations(points, 2))


def add_points(points, n, sample):
    tries = 0
    while len(points) < n:
        tries += 1
        assert tries < 10**6, "Generator could not finish"
        p = sample()
        if p not in points and no_collinear(points, p):
            points.append(p)
    return points


def uniform(n, rng):
    return add_points([], n, lambda: (rng.randint(0, 9999), rng.randint(0, 9999)))


def convex_position(n, rng):
    # Points on y = x^2 are in convex position and no three are collinear.
    return [(x, x*x) for x in sorted(rng.sample(range(100), n))]


def one_interior(n, rng):
    # n - 1 points in convex position and one point strictly inside their hull.
    while True:
        hull = convex_position(n-1, rng)  # Counterclockwise, sorted by x.
        xs, ys = [p[0] for p in hull], [p[1] for p in hull]
        for _ in range(10000):
            p = (rng.randint(min(xs), max(xs)), rng.randint(min(ys), max(ys)))
            strictly_inside = all(direction(hull[i], hull[(i+1) % len(hull)], p) > 0
                                  for i in range(len(hull)))
            if strictly_inside and no_collinear(hull, p):
                return hull + [p]


def triangle_hull(n, rng):
    # Only three hull points. All the others are inside.
    def sample():
        x = rng.randint(1, 9997)
        return (x, rng.randint(1, 9998-x))
    return add_points([(0, 0), (9999, 0), (0, 9999)], n, sample)


def clusters(n, rng):
    centres = [(1500, 1500), (8500, 8500)]
    def sample():
        cx, cy = rng.choice(centres)
        return (cx + rng.randint(-150, 150), cy + rng.randint(-150, 150))
    return add_points([], n, sample)


def thin_band(n, rng):
    # Almost collinear points, the hardest case for the orientation tests.
    def sample():
        x = rng.randint(0, 9999)
        return (x, min(9999, x//3 + rng.randint(0, 40)))
    return add_points([], n, sample)


def corners(n, rng):
    return add_points([(0, 0), (9999, 0), (9999, 9999), (0, 9999)], n,
                      lambda: (rng.randint(0, 9999), rng.randint(0, 9999)))


def small_grid(n, rng):
    # Coordinates 0..20: many near-degenerate triangles.
    return add_points([], n, lambda: (rng.randint(0, 20), rng.randint(0, 20)))


CONFIGURATIONS = {
    "uniform": uniform, "convex position": convex_position,
    "one interior point": one_interior, "triangle hull": triangle_hull,
    "two clusters": clusters, "thin band": thin_band, "corners": corners,
}
SIZES = {"minimum (3)": 3, "4": 4, "small (8)": 8, "medium (40)": 40, "large (150)": 150}
EXAMPLE_2 = [(0, 5), (1, 1), (3, 3), (4, 0), (6, 2), (8, 6), (5, 4), (2, 7)]


def valid(config, n):
    if config in ("one interior point", "corners") and n < 4:
        return False
    if config in ("convex position", "one interior point"):
        return n <= 100  # Points on y = x^2 must stay inside [0, 9999].
    return True


# ---------------------------------------------------------------------------
# Black box tests
# ---------------------------------------------------------------------------
class BlackBox(unittest.TestCase):

    def test_BB1_equivalence_class_combinations(self):
        """Every configuration with every size class, three seeds each."""
        rng = random.Random(1)
        for config, make in CONFIGURATIONS.items():
            for size_name, n in SIZES.items():
                if not valid(config, n):
                    continue
                points = make(n, rng)
                for name, solve in IMPLEMENTATIONS.items():
                    for seed in (1, 301, 2026):
                        with self.subTest(impl=name, config=config, size=size_name, seed=seed):
                            check_polygon(self, points, solve(points, seed=seed))

    def test_BB2_known_answers(self):
        """Inputs whose minimum area is known without brute force."""
        rng = random.Random(2)
        for name, solve in IMPLEMENTATIONS.items():
            for _ in range(20):
                triangle = uniform(3, rng)
                with self.subTest(impl=name, case="three points"):
                    self.assertEqual(area(solve(triangle)), hull_area(triangle))
            for n in (4, 5, 10, 50, 100):
                points = convex_position(n, rng)
                with self.subTest(impl=name, case="convex position", n=n):
                    # The convex hull is the only polygonization.
                    self.assertEqual(area(solve(points)), hull_area(points))

    def test_BB3_never_below_optimum(self):
        """Compare with brute force on small inputs. Area >= optimum."""
        rng = random.Random(3)
        cases = [EXAMPLE_2] + [uniform(n, rng) for n in (4, 5, 6, 7) for _ in range(25)]
        cases += [small_grid(n, rng) for n in (5, 6, 7) for _ in range(15)]
        for points in cases:
            optimum = brute_force_minimum(points)
            for name, solve in IMPLEMENTATIONS.items():
                with self.subTest(impl=name, points=points):
                    poly = solve(points)
                    check_polygon(self, points, poly)
                    self.assertGreaterEqual(area(poly), optimum)

    def test_BB4_seed_and_rounds(self):
        """Same seed gives the same polygon. More rounds never increase the area."""
        rng = random.Random(4)
        for name, solve in IMPLEMENTATIONS.items():
            for _ in range(10):
                points = uniform(30, rng)
                with self.subTest(impl=name):
                    self.assertEqual(solve(points, seed=7), solve(points, seed=7))
                    one = solve(points, seed=7, rounds=1)
                    three = solve(points, seed=7, rounds=3)
                    check_polygon(self, points, three)
                    self.assertLessEqual(area(three), area(one))

    def test_BB5_invalid_inputs(self):
        """Inputs outside the specification must be rejected."""
        bad = {
            "empty": [], "one point": [(1, 1)], "two points": [(1, 1), (5, 2)],
            "duplicate point": [(0, 0), (5, 0), (0, 5), (5, 0)],
        }
        for name, solve in IMPLEMENTATIONS.items():
            for case, points in bad.items():
                with self.subTest(impl=name, case=case):
                    with self.assertRaises(ValueError):
                        solve(points)
            with self.subTest(impl=name, case="rounds = 0"):
                with self.assertRaises(ValueError):
                    solve([(0, 0), (5, 0), (0, 5)], rounds=0)

    def test_BB6_random_stress(self):
        """Many small random inputs on a small grid."""
        rng = random.Random(6)
        for i in range(1500):
            n = rng.randint(3, 12)
            points = small_grid(n, rng)
            for name, solve in IMPLEMENTATIONS.items():
                with self.subTest(impl=name, instance=i):
                    check_polygon(self, points, solve(points, seed=i))

    def test_BB7_input_order(self):
        """Shuffling the input must still give a valid polygon of the same points."""
        rng = random.Random(7)
        for name, solve in IMPLEMENTATIONS.items():
            for _ in range(20):
                points = uniform(25, rng)
                shuffled = points[:]
                rng.shuffle(shuffled)
                with self.subTest(impl=name):
                    check_polygon(self, shuffled, solve(shuffled))


# ---------------------------------------------------------------------------
# White box tests for the Python version (Deck 10, p. 7)
# ---------------------------------------------------------------------------
class WhiteBox(unittest.TestCase):

    def test_WB1_random_triangle_fallback(self):
        """Decision 'RT failed n times': force the RGT fallback in initial_triangle."""
        # A triangle hull with one point inside. Only one of the four triples is
        # empty-free, so RT fails with probability 1/4 per try.
        points = [(0, 0), (100, 0), (0, 100), (30, 30)]
        fallback = None
        for seed in range(500):
            rng = random.Random(seed)
            calls = []
            original = rng.sample
            def sample(population, k):
                calls.append(k)
                return original(population, k)
            rng.sample = sample
            tri = py_impl.initial_triangle(points, 4, rng)
            if calls.count(3) == len(points):  # All RT tries failed.
                fallback = tri
                break
        self.assertIsNotNone(fallback, "Fallback branch was not reached")
        self.assertGreater(direction(*fallback), 0)
        others = [p for p in points if p not in fallback]
        self.assertFalse(any(py_impl.inside(*fallback, r) for r in others))

    def test_WB2_initial_triangle_orientation(self):
        """Both outcomes of 'cross < 0' in RT and RGT give a CCW empty triangle."""
        rng = random.Random(8)
        points = uniform(30, rng)
        for strategy in (1, 4):
            for seed in range(40):
                tri = py_impl.initial_triangle(points, strategy, random.Random(seed))
                self.assertGreater(direction(*tri), 0)
                self.assertFalse(any(py_impl.inside(*tri, r) for r in points if r not in tri))

    def test_WB3_hull_test(self):
        """keeps_hull_empty: one point that passes and one that fails."""
        polygon = [(0, 0), (10, 0), (0, 10)]
        hull_edges = list(py_impl.edges(py_impl.convex_hull(polygon)))
        near, far = (6, 6), (20, 20)
        self.assertTrue(py_impl.keeps_hull_empty(hull_edges, [near, far], near))
        self.assertFalse(py_impl.keeps_hull_empty(hull_edges, [near, far], far))

    def test_WB4_can_insert(self):
        """can_insert: an edge that is blocked and one that is free."""
        # Concave polygon. From q, edge 0 is hidden behind the notch.
        polygon = [(0, 0), (10, 0), (10, 10), (5, 3), (0, 10)]
        boundary = list(py_impl.edges(polygon))
        self.assertTrue(py_impl.can_insert(boundary, 0, (5, -5)))
        self.assertFalse(py_impl.can_insert(boundary, 0, (5, 20)))

    def test_WB5_distance_cases(self):
        """distance_squared: q before a, after b, and beside the segment."""
        a, b = (0, 0), (10, 0)
        self.assertEqual(py_impl.distance_squared(a, b, (-3, 4)), 25)
        self.assertEqual(py_impl.distance_squared(a, b, (13, 4)), 25)
        self.assertEqual(py_impl.distance_squared(a, b, (5, 4)), 16)

    def test_WB6_each_strategy(self):
        """Every strategy A1 to A6 runs alone and gives a valid polygon."""
        rng = random.Random(9)
        for n in (4, 10, 40):
            points = uniform(n, rng)
            for strategy in range(1, 7):
                with self.subTest(n=n, strategy=strategy):
                    poly = py_impl.build_polygon(points, strategy, random.Random(strategy))
                    check_polygon(self, points, poly)

    def test_WB7_counterclockwise_invariant(self):
        """The proof keeps the polygon counterclockwise, so 'cross < 0' always
        means the exterior side. Check the invariant on the final polygons."""
        rng = random.Random(10)
        for i in range(300):
            points = small_grid(rng.randint(4, 12), rng)
            for strategy in range(1, 7):
                poly = py_impl.build_polygon(points, strategy, random.Random(i))
                signed = sum(a[0]*b[1] - b[0]*a[1] for a, b in py_impl.edges(poly))
                self.assertGreater(signed, 0)

    @unittest.skipUnless("C++" in IMPLEMENTATIONS, "C++ version not built")
    def test_WB8_cpp_random_triangle_fallback(self):
        """The same fallback decision in rs_map.cpp. RT is used by A4 to A6, so
        with enough seeds all n tries fail at least once (seen in gcov)."""
        points = [(0, 0), (100, 0), (0, 100), (30, 30)]
        for seed in range(3000):
            check_polygon(self, points, IMPLEMENTATIONS["C++"](points, seed=seed))

    def test_WB9_details_and_validate(self):
        """details=True path, and validate rejecting broken polygons."""
        points = EXAMPLE_2
        best, winner, orders = py_impl.RS_MAP(points, details=True)
        self.assertEqual(len(orders), 6*len(points))
        self.assertEqual(area(best), area([points[i] for i in orders[winner*8:(winner+1)*8]]))
        py_impl.validate(points, best)
        with self.assertRaises(ValueError):
            py_impl.validate(points, best[:-1])            # Missing vertex
        with self.assertRaises(ValueError):
            py_impl.validate(points, best[::-1])           # Clockwise
        bowtie = [(0, 0), (10, 0), (10, 10), (2, -3), (0, 10)]
        with self.assertRaises(ValueError):
            py_impl.validate(bowtie, bowtie)               # Self-intersection


if __name__ == "__main__":
    unittest.main(verbosity=2)