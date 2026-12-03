"""Make the labelled graphs from results/*.csv.  Run: python3 plot.py"""
import csv
import collections
import math
import statistics as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"OST (AVL+sizes)": "#257de0", "Sort per query": "#f47230", "Sorted list + bisect": "#00b894"}
MK = {"OST (AVL+sizes)": "o", "Sort per query": "s", "Sorted list + bisect": "^"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "figure.dpi": 100})


def rd(name):
    return list(csv.DictReader(open(f"results/{name}")))


def style(ax, title, xl, yl):
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
    ax.set_xlabel(xl)
    ax.set_ylabel(yl)
    ax.set_axisbelow(True)


def series_plot(ax, data, xs, label_offsets=None):
    for name, d in data.items():
        med = [st.median(d[x]) for x in xs]
        lo = [med[i] - min(d[x]) for i, x in enumerate(xs)]
        hi = [max(d[x]) - med[i] for i, x in enumerate(xs)]
        ax.errorbar(xs, med, yerr=[lo, hi], color=COL[name], marker=MK[name], ms=6, lw=2,
                    capsize=2, mfc=COL[name], mec="white", mew=1, label=name)


# Fig 1: scaling, mixed workload
d = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rd("scaling.csv"):
    if r["op"] == "all":
        d[r["structure"]][int(r["n"])].append(float(r["us_per_op"]))
xs = sorted(next(iter(d.values())))
fig, ax = plt.subplots(figsize=(6.4, 3.8))
series_plot(ax, d, xs)
ax.set_xscale("log"); ax.set_yscale("log")
style(ax, "Time per operation, mixed workload",
      "Number of stored elements n (log scale)", "Time per operation, microseconds (log scale)")
ax.legend(frameon=False, loc="upper left")
fig.text(0.01, 0.01, "Mix: 25% each insert, delete, rank, kth.\nMarkers: median of 5 repetitions (3 for Sort per query at n >= 50,000); bars: min to max.",
         fontsize=7.5, color=MUTED)
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig("results/fig1_scaling.png", dpi=200); plt.close(fig)

# Fig 2: operation counts of the tree
rows = rd("opcounts.csv")
fig, ax = plt.subplots(figsize=(6.4, 3.6))
lab = {"ins": "insert", "del": "delete", "rank": "rank", "kth": "kth"}
cols = {"ins": "#257de0", "del": "#f47230", "rank": "#00b894", "kth": "#6a4ce2"}
mks = {"ins": "o", "del": "s", "rank": "^", "kth": "D"}
ns = sorted({int(r["n"]) for r in rows})
for op in ("ins", "del", "rank", "kth"):
    ys = [float(r["mean_visits"]) for r in rows if r["op"] == op]
    ax.plot(ns, ys, color=cols[op], marker=mks[op], ms=6, lw=2, mec="white", label=lab[op])
ref = [1.44 * math.log2(n) for n in ns]
ax.plot(ns, ref, color=MUTED, ls="--", lw=1.2, label="AVL worst-case height bound 1.44 log2(n)")
ax.set_xscale("log")
style(ax, "Tree: nodes visited per operation (grows like log n)",
      "Number of stored elements n (log scale)", "Mean nodes visited per operation")
ax.legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout(); fig.savefig("results/fig2_opcounts.png", dpi=200); plt.close(fig)

# Fig 3: workload mix
m = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rd("mix.csv"):
    m[r["structure"]][float(r["update_fraction"])].append(float(r["us_per_op"]))
xs = sorted(next(iter(m.values())))
fig, ax = plt.subplots(figsize=(6.4, 3.6))
series_plot(ax, m, xs)
ax.set_yscale("log")
style(ax, "Time per operation vs update fraction (n = 20,000)",
      "Fraction of operations that are insert/delete (rest are rank/kth queries)",
      "Time per operation, microseconds (log scale)")
ax.legend(frameon=False, loc="center left", fontsize=8)
fig.tight_layout(); fig.savefig("results/fig3_mix.png", dpi=200); plt.close(fig)

# Fig 4: large-n updates
L = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rd("large_updates.csv"):
    L[r["structure"]][int(r["n"])].append(float(r["us_per_update"]))
small = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rd("scaling.csv"):
    if r["op"] in ("ins", "del") and r["structure"] != "Sort per query":
        small[r["structure"]][int(r["n"])].append(float(r["us_per_op"]))
fig, ax = plt.subplots(figsize=(6.4, 3.6))
for name in ("OST (AVL+sizes)", "Sorted list + bisect"):
    pts = {}
    for n, v in small[name].items():
        pts[n] = [st.mean(v)]  # mean of ins and del medians per rep handled below
    xs_all, ys = [], []
    for n in sorted(small[name]):
        xs_all.append(n); ys.append(st.median(small[name][n]))
    for n in sorted(L[name]):
        xs_all.append(n); ys.append(st.median(L[name][n]))
    ax.plot(xs_all, ys, color=COL[name], marker=MK[name], ms=6, lw=2, mec="white", label=name)
ax.set_xscale("log"); ax.set_yscale("log")
style(ax, "Cost of one insert or delete as n grows (n up to 1,000,000)",
      "Number of stored elements n (log scale)", "Time per update, microseconds (log scale)")
ax.legend(frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig("results/fig4_updates_large.png", dpi=200); plt.close(fig)

# Fig 5: degenerate tree
rows = rd("degenerate.csv")
fig, ax = plt.subplots(figsize=(6.4, 3.4))
for var, c, mk in (("AVL", "#257de0", "o"), ("no rebalancing", "#f47230", "s")):
    xs = [int(r["n"]) for r in rows if r["variant"] == var]
    ys = [int(r["build_visits"]) for r in rows if r["variant"] == var]
    ax.plot(xs, ys, color=c, marker=mk, ms=6, lw=2, mec="white", label=var)
ax.set_xscale("log"); ax.set_yscale("log")
style(ax, "Ascending insertion of n keys: total nodes visited",
      "Number of keys n (log scale)", "Total nodes visited (log scale)")
ax.legend(frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig("results/fig5_degenerate.png", dpi=200); plt.close(fig)
print("figures written")
