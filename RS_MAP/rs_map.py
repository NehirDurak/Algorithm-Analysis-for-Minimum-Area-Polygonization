"""Python interface to the six RS-MAP strategies. Requires a C++17 compiler."""
import ctypes as ct
import subprocess
import sys
from pathlib import Path

src = Path(__file__).with_suffix(".cpp")
lib = src.with_suffix(".dylib" if sys.platform == "darwin" else ".so")
if not lib.exists() or lib.stat().st_mtime < src.stat().st_mtime:
    subprocess.run(["c++", "-std=c++17", "-O3", "-fPIC", "-shared", str(src),
                    "-o", str(lib)], check=True)
solve = ct.CDLL(str(lib.resolve())).solve
ptr = ct.POINTER(ct.c_int)
solve.argtypes = [ct.c_int, ptr, ct.c_uint, ct.c_int, ptr]
solve.restype = ct.c_int


def RS_MAP(points, seed=301, rounds=1, details=False):
    """Q4 inputs only. Each round constructs six candidates. Return the best."""
    n = len(points)
    if n < 3 or rounds < 1 or len(set(map(tuple, points))) != n:
        raise ValueError("Expected >=3 distinct points and positive rounds")
    if any(len(p)!=2 or any(type(x)!=int or not 0<=x<=9999 for x in p) for p in points):
        raise ValueError("Expected Q4 integer coordinates in [0,9999]")
    coords = (ct.c_int * (2*n))(*(x for p in points for x in p))
    orders = (ct.c_int * (6*rounds*n))()
    winner = solve(n, coords, seed, rounds, orders)
    if winner < 0:
        raise RuntimeError("No valid insertion. Check general position.")
    best = [points[i] for i in orders[winner*n:(winner+1)*n]]
    return (best, winner, orders) if details else best
