"""Q2.2: Greedy insertion for Minimum Area Polygonization.

Input: at least three distinct integer points, no three collinear (Q4).
Output: counterclockwise vertices, with an implicit last-to-first edge.
"""


def Cross(a, b, c):
    return ((b[0] - a[0]) * (c[1] - a[1])
            - (b[1] - a[1]) * (c[0] - a[0]))


def TwoSegmentsIntersect(a, b, c, d):
    """Proper crossing test for four distinct points in general position."""
    return (Cross(a, b, c) * Cross(a, b, d) < 0 and
            Cross(c, d, a) * Cross(c, d, b) < 0)


def CanInsert(P, j, q):
    """Check the two replacement segments against all retained edges."""
    k = len(P)
    u, v = P[j], P[(j + 1) % k]
    for i, a in enumerate(P):
        if i == j:
            continue
        b = P[(i + 1) % k]
        if u != a and u != b and TwoSegmentsIntersect(u, q, a, b):
            return False
        if v != a and v != b and TwoSegmentsIntersect(q, v, a, b):
            return False
    return True


def GreedyInsertionMAP(S):
    points = sorted(S, key=lambda p: (p[0], p[1]))
    if len(points) < 3:
        raise ValueError("At least three points are required.")
    P = points[:3]
    orientation = Cross(*P)
    if orientation == 0:
        raise ValueError("The initial triangle is degenerate.")
    if orientation < 0:
        P[1], P[2] = P[2], P[1]

    for q in points[3:]:
        bestCost = float("inf")
        pos = None
        for j, u in enumerate(P):
            v = P[(j + 1) % len(P)]
            c = Cross(u, v, q)
            # Negative means exterior. Absolute cross is twice the added area.
            if c < 0 and abs(c) < bestCost and CanInsert(P, j, q):
                bestCost = abs(c)
                pos = j
        if pos is None:
            raise ValueError(f"No valid insertion for {q}. Check general position.")
        P.insert(pos + 1, q)
    return P
