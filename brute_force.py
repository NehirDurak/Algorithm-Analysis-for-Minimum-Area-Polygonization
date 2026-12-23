"""Section 2.1: Brute force algorithm for Minimum Area Polygonization.

Input: at least three distinct points, no three collinear (Q4).
Output: (counterclockwise vertices of a minimum area polygon, its area,
number of simple polygonizations). Run directly to check Example 2.
The geometry helpers are written independently of heuristic.py so that
a bug there cannot also affect the ground truth.
"""
import math


def Cross(a, b, c):
    return ((b[0] - a[0]) * (c[1] - a[1])
            - (b[1] - a[1]) * (c[0] - a[0]))


def TwoSegmentsIntersect(a, b, c, d):
    """Proper crossing test, valid for nonadjacent edges in general position."""
    return (Cross(a, b, c) * Cross(a, b, d) < 0 and
            Cross(c, d, a) * Cross(c, d, b) < 0)


def IsSimple(P):
    n = len(P)
    for i in range(n - 2):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue  # The first and last edges are neighbours.
            if TwoSegmentsIntersect(P[i], P[i + 1], P[j], P[(j + 1) % n]):
                return False
    return True


def TwiceSignedArea(P):
    return sum(a[0] * b[1] - a[1] * b[0] for a, b in zip(P, P[1:] + P[:1]))


def BruteForceMAP(S):
    n = len(S)
    if n < 3 or len(set(map(tuple, S))) != n:
        raise ValueError("At least three distinct points are required.")
    A = list(range(n))  # Labels. A[0] stays fixed.
    best, bestArea, simple = None, math.inf, 0

    def Permute(k):
        nonlocal best, bestArea, simple
        if k == n:
            if A[1] < A[n - 1]:  # Skip the reversed ordering.
                P = [S[i] for i in A]
                if IsSimple(P):
                    simple += 1
                    area = abs(TwiceSignedArea(P))
                    if area < bestArea:
                        bestArea, best = area, A[:]
            return
        for i in range(k, n):
            A[k], A[i] = A[i], A[k]
            Permute(k + 1)
            A[k], A[i] = A[i], A[k]

    Permute(1)
    P = [S[i] for i in best]
    if TwiceSignedArea(P) < 0:
        P = P[:1] + P[:0:-1]  # Same polygon, counterclockwise.
    return P, bestArea / 2, simple


if __name__ == "__main__":
    example2 = [(0, 5), (1, 1), (3, 3), (4, 0), (6, 2), (8, 6), (5, 4), (2, 7)]
    polygon, area, count = BruteForceMAP(example2)
    print("Example 2:", count, "simple polygonizations, minimum area", area)
    print("Polygon:", polygon)
    assert (count, area) == (27, 18.5)
