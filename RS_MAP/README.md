# CS301 • RS-MAP
Open this folder in VS Code. Run from its terminal on macOS or Linux with a C++17 compiler, Python 3, SciPy and Matplotlib.

    /opt/anaconda3/bin/python3 performance.py

Or use python3 performance.py in an environment with those packages. The first import compiles rs_map.cpp before timing. The benchmark replaces q5_results. Keep a copy before rerunning. For a single Q4 point set in general position, use from rs_map import RS_MAP and call RS_MAP(points, seed=301). No three points may be collinear.

Based on M. T. Taranilla, E. O. Gagliardi and G. Hernández Peñalver, Approaching Minimum Area Polygonization (CACIC 2011), sections 2 and 3.2, https://sedici.unlp.edu.ar/handle/10915/18574 . Our budget is one round of A1–A6 per instance, versus 1,000 constructions per instance in their experiment. RT tries at most n random triples before falling back to RGT. GP uses Euclidean distance to the polygon boundary. Each trial uses the next draws of a seeded C++ generator. For fixed seed use the same compiler and standard library to reproduce the exact shuffle.

Q5 uses all 32 inputs per size, one timing per input including all six constructions, input conversion and winner selection. It excludes compilation, input files, warm-up, validation and analysis. The CSV includes the seed, winning strategy, area, and vertex order (zero-based indices into that instance). Summary intervals use Student's t with N−1 degrees of freedom. The plot and fit describe these sizes only.
