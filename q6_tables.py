"""Section 6 tables as PNG images for the report, drawn from the CSV files in q6_results.
Run python3 q6_tables.py after quality.py and reachability.py. Needs matplotlib.
"""
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parent / "q6_results"
FONT_SIZE = 11
ROW = 0.26  # inches
plt.rcParams["font.family"] = "Times New Roman"  # The font of the report.


def Read(name):
    with (OUT / name).open(newline="") as f:
        return list(csv.DictReader(f))


def DrawTable(path, widths, groups, header, rows):
    """A booktabs-style table. groups: (label, first column, end column) spans."""
    W, top = sum(widths), 0.08
    levels = 2 if groups else 1
    H = 2*top + (levels + len(rows)) * ROW + 0.08
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    xs = [sum(widths[:i]) for i in range(len(widths) + 1)]
    centers = [(xs[i] + xs[i+1]) / 2 for i in range(len(widths))]
    y = top
    ax.plot([0, W], [y, y], color="black", lw=1.2)
    if groups:
        for label, a, b in groups:
            ax.text((xs[a] + xs[b]) / 2, y + ROW/2, label, ha="center", va="center",
                    fontsize=FONT_SIZE, fontweight="bold")
            ax.plot([xs[a] + 0.06, xs[b] - 0.06], [y + ROW - 0.02]*2, color="black", lw=0.6)
        y += ROW
    for x, label in zip(centers, header):
        ax.text(x, y + ROW/2, label, ha="center", va="center", fontsize=FONT_SIZE, fontweight="bold")
    y += ROW
    ax.plot([0, W], [y, y], color="black", lw=0.8)
    for row in rows:
        for x, value in zip(centers, row):
            ax.text(x, y + ROW/2 + 0.01, value, ha="center", va="center", fontsize=FONT_SIZE)
        y += ROW
    ax.plot([0, W], [y + 0.02, y + 0.02], color="black", lw=1.2)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


def Time(ms):
    if ms >= 1000:
        return f"{ms / 1000:.1f} s"
    if ms >= 100:
        return f"{ms / 1000:.2f} s"
    return f"{ms:.0f} ms" if ms >= 10 else f"{ms:.1f} ms" if ms >= 1 else f"{ms:.2f} ms"


summary = {(int(r["n"]), r["algorithm"]): r for r in Read("quality_summary.csv")}
sizes = sorted({n for n, _ in summary})

rows = []
for n in sizes:
    row = [str(n)]
    for name in ("greedy", "rsmap_cpp", "rsmap_python"):
        r = summary[(n, name)]
        row += [f"{float(r['mean_ratio']):.3f} ± {float(r['margin']):.3f}",
                f"{r['optimal_found']}/{r['N']}"]
    rows.append(row)
DrawTable(OUT / "table_6_1.png", [0.5] + [1.3, 0.7]*3,
          [("Greedy insertion", 1, 3), ("RS-MAP (C++)", 3, 5), ("RS-MAP (Python)", 5, 7)],
          ["n"] + ["Mean ratio ± b", "Optimal"]*3, rows)

rows = [[r["n"], f"{math.factorial(int(r['n']) - 1) // 2:,}",
         f"{float(r['mean_simple_polygonizations']):,.1f}", Time(float(r["mean_brute_force_ms"]))]
        for r in Read("ground_truth_summary.csv")]
DrawTable(OUT / "table_6_2.png", [0.6, 1.9, 2.1, 1.9], None,
          ["n", "Orderings (n − 1)!/2", "Mean simple polygonizations", "Mean brute force time"], rows)

rows = [[r["n"], f"{r['optimum_constructible']}/{r['N']}",
         f"{float(r['mean_best_ratio']):.3f}", f"{float(r['max_best_ratio']):.3f}",
         f"{float(summary[(int(r['n']), 'rsmap_cpp')]['mean_ratio']):.3f}",
         f"{float(summary[(int(r['n']), 'rsmap_python')]['mean_ratio']):.3f}",
         f"{100 * float(r['mean_constructible_share']):.0f}%"]
        for r in Read("reachability_summary.csv")]
DrawTable(OUT / "table_6_3.png", [0.45, 1.55, 0.8, 0.8, 0.8, 0.8, 1.6],
          [("Best constructible ratio", 2, 4), ("RS-MAP mean ratio", 4, 6)],
          ["n", "Optimum constructible", "Mean", "Max", "C++", "Python", "Constructible share"], rows)
