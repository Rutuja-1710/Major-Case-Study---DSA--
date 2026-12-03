"""Large-n update experiment: where does the O(n) shift of the sorted array start to hurt?
Run:  python3 bench_large.py      (appends results/large_updates.csv)
Updates only (50% insert / 50% delete).  The sorted list is built with sorted() (O(n log n),
not n insertions); the tree is built by n inserts.  Each repetition's operations are undone
(untimed) afterwards so the structure returns to its original contents."""
import csv, gc, random, statistics, sys, time
from ost import OrderStatisticTree
from baselines import SortedListBisect

sys.setrecursionlimit(20000)
rows = []
for n in (200_000, 500_000, 1_000_000):
    rng = random.Random(n)
    initial = [rng.randrange(10 * n) for _ in range(n)]
    sl = SortedListBisect()
    sl.a = sorted(initial)
    t = OrderStatisticTree()
    for v in initial:
        t.insert(v)
    for rep in range(3):
        r2 = random.Random(rep * 7 + n)
        present = list(initial)
        ops = []
        for _ in range(400):
            if r2.random() < 0.5:
                i = r2.randrange(len(present))
                present[i], present[-1] = present[-1], present[i]
                ops.append(("del", present.pop()))
            else:
                x = r2.randrange(10 * n)
                present.append(x)
                ops.append(("ins", x))
        for name, s in (("OST (AVL+sizes)", t), ("Sorted list + bisect", sl)):
            gc.collect(); gc.disable()
            t0 = time.perf_counter()
            for op, x in ops:
                (s.insert if op == "ins" else s.delete)(x)
            el = time.perf_counter() - t0
            gc.enable()
            for op, x in reversed(ops):           # undo, untimed
                (s.delete if op == "ins" else s.insert)(x)
            rows.append([n, name, rep, round(el / len(ops) * 1e6, 2)])
        print(n, rep, rows[-2][3], rows[-1][3], flush=True)
    t.check_invariants()
with open("results/large_updates.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["n", "structure", "rep", "us_per_update"])
    w.writerows(rows)
