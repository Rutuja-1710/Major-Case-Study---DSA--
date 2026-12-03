"""Benchmark harness.  Run:  python3 bench.py     (writes CSV files into ./results)

Design
  * Workloads are generated once from a fixed seed and replayed on every structure.
  * A separate UNTIMED pass checks that all structures return identical answers
    (correctness status) and records OST node-visit counts per operation.
  * The TIMED pass times each operation with perf_counter, GC disabled, repeated REPS times.
"""
import csv
import gc
import math
import os
import platform
import random
import statistics
import sys
import time
import tracemalloc
from bisect import bisect_left

from ost import OrderStatisticTree
from baselines import SortPerQuery, SortedListBisect

sys.setrecursionlimit(20000)
OUT = "results"
os.makedirs(OUT, exist_ok=True)
FACTORIES = {"OST (AVL+sizes)": OrderStatisticTree,
             "Sort per query": SortPerQuery,
             "Sorted list + bisect": SortedListBisect}
TYPES = ("ins", "del", "rank", "kth")


def make_workload(n, q, update_frac, seed):
    rng = random.Random(seed)
    initial = [rng.randrange(10 * n) for _ in range(n)]
    present = list(initial)
    ops = []
    for _ in range(q):
        if rng.random() < update_frac:
            if present and rng.random() < 0.5:
                i = rng.randrange(len(present))
                present[i], present[-1] = present[-1], present[i]
                ops.append(("del", present.pop()))
            else:
                x = rng.randrange(10 * n)
                present.append(x)
                ops.append(("ins", x))
        else:
            if present and rng.random() < 0.5:
                ops.append(("kth", rng.randint(1, len(present))))
            else:
                ops.append(("rank", rng.randrange(10 * n)))
    return initial, ops


def build(factory, initial):
    s = factory()
    for v in initial:
        s.insert(v)
    return s


def dispatch(s):
    return {"ins": s.insert, "del": s.delete, "rank": s.rank, "kth": s.kth}


def verify_and_count(initial, ops):
    """Untimed: run all structures, compare every answer, collect OST visits per op type."""
    structs = {name: build(f, initial) for name, f in FACTORIES.items()}
    ost = structs["OST (AVL+sizes)"]
    visits = {t: [] for t in TYPES}
    ok = True
    for op, arg in ops:
        answers = []
        for name, s in structs.items():
            before = getattr(s, "visits", 0)
            answers.append(dispatch(s)[op](arg))
            if s is ost:
                visits[op].append(s.visits - before)
        if len(set(answers)) != 1:
            ok = False
    ost.check_invariants()
    return ok, visits, ost.height()


def timed_run(factory, initial, ops):
    s = build(factory, initial)
    m = dispatch(s)
    tot = dict.fromkeys(TYPES, 0.0)
    cnt = dict.fromkeys(TYPES, 0)
    pc = time.perf_counter
    gc.collect()
    gc.disable()
    for op, arg in ops:
        f = m[op]
        a = pc()
        f(arg)
        b = pc()
        tot[op] += b - a
        cnt[op] += 1
    gc.enable()
    return tot, cnt


def write_csv(name, header, rows):
    with open(os.path.join(OUT, name), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


# ------------------------------------------------------------------ experiment A
def exp_scaling():
    sizes = [1000, 5000, 10000, 20000, 50000, 100000]
    Q = 1000
    rows, vrows = [], []
    for n in sizes:
        initial, ops = make_workload(n, Q, 0.5, seed=1000 + n)
        ok, visits, h = verify_and_count(initial, ops)
        for t in TYPES:
            vrows.append([n, t, len(visits[t]), round(statistics.mean(visits[t]), 2), max(visits[t]), h, ok])
        for name, f in FACTORIES.items():
            reps = 3 if (name == "Sort per query" and n >= 50000) else 5
            for rep in range(reps):
                tot, cnt = timed_run(f, initial, ops)
                total_us = sum(tot.values()) / sum(cnt.values()) * 1e6
                rows.append([n, name, rep, "all", round(total_us, 3), sum(cnt.values())])
                for t in TYPES:
                    if cnt[t]:
                        rows.append([n, name, rep, t, round(tot[t] / cnt[t] * 1e6, 3), cnt[t]])
        print("scaling n =", n, "correct =", ok, flush=True)
    write_csv("scaling.csv", ["n", "structure", "rep", "op", "us_per_op", "ops"], rows)
    write_csv("opcounts.csv", ["n", "op", "ops", "mean_visits", "max_visits", "tree_height", "all_answers_match"], vrows)


# ------------------------------------------------------------------ experiment B
def exp_mix():
    n, Q = 20000, 1000
    rows = []
    for u in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0):
        initial, ops = make_workload(n, Q, u, seed=77)
        ok, _, _ = verify_and_count(initial, ops)
        for name, f in FACTORIES.items():
            for rep in range(3):
                tot, cnt = timed_run(f, initial, ops)
                rows.append([u, name, rep, round(sum(tot.values()) / sum(cnt.values()) * 1e6, 3), ok])
        print("mix u =", u, "correct =", ok, flush=True)
    write_csv("mix.csv", ["update_fraction", "structure", "rep", "us_per_op", "all_answers_match"], rows)


# ------------------------------------------------------------------ experiment C
def exp_degenerate():
    rows = []
    for n in (250, 500, 1000, 2000):
        for balanced in (True, False):
            t = OrderStatisticTree(balanced=balanced)
            t0 = time.perf_counter()
            for v in range(n):                        # ascending (sorted) insertion order
                t.insert(v)
            build_s = time.perf_counter() - t0
            build_visits = t.visits
            t.visits = 0
            for k in (1, n // 2, n):
                t.kth(k)
            rows.append([n, "AVL" if balanced else "no rebalancing", t.height(),
                         build_visits, round(t.visits / 3, 1), round(build_s * 1e3, 2)])
        print("degenerate n =", n, flush=True)
    write_csv("degenerate.csv", ["n", "variant", "height", "build_visits", "mean_kth_visits", "build_ms"], rows)


# ------------------------------------------------------------------ experiment D
def exp_datasets():
    n = 20000
    rng = random.Random(5)
    sets = {
        "random distinct": rng.sample(range(10 * n), n),
        "ascending": list(range(n)),
        "descending": list(range(n, 0, -1)),
        "all equal": [7] * n,
        "10 distinct values": [rng.randrange(10) for _ in range(n)],
        "sawtooth": [i % 1000 for i in range(n)],
    }
    rows = []
    for name, data in sets.items():
        t = OrderStatisticTree()
        t0 = time.perf_counter()
        for v in data:
            t.insert(v)
        build_ms = (time.perf_counter() - t0) * 1e3
        t.check_invariants()
        ok = t.to_sorted_list() == sorted(data) and all(t.kth(k) == s for k, s in
                                                        zip(range(1, n + 1, 997), sorted(data)[0::997]))
        rows.append([name, n, len(set(data)), t.height(), round(build_ms, 1), ok])
    write_csv("datasets.csv", ["dataset", "n", "distinct_keys", "avl_height", "build_ms", "verified"], rows)


# ------------------------------------------------------------------ experiment E
class CountingKey:
    count = 0
    __slots__ = ("v",)

    def __init__(self, v):
        self.v = v

    def __lt__(self, other):
        CountingKey.count += 1
        return self.v < other.v


def exp_memory_and_compares():
    rows, crow = [], []
    for n in (1000, 10000, 100000):
        rng = random.Random(n)
        keys = [rng.randrange(10 * n) for _ in range(n)]
        for name, f in FACTORIES.items():
            tracemalloc.start()
            s = build(f, keys)
            cur, _ = tracemalloc.get_traced_memory()
            tracemalloc.reset_peak()
            s.kth(n // 2)
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            rows.append([n, name, cur, round(cur / n, 1), peak - cur])
        wrapped = [CountingKey(v) for v in keys]
        CountingKey.count = 0
        sorted(wrapped)
        crow.append([n, CountingKey.count, round(n * math.log2(n))])
    write_csv("memory.csv", ["n", "structure", "structure_bytes", "bytes_per_element", "extra_bytes_during_one_kth"], rows)
    write_csv("sort_comparisons.csv", ["n", "measured_comparisons_one_sort", "n_log2_n"], crow)


if __name__ == "__main__":
    with open(os.path.join(OUT, "environment.txt"), "w") as fh:
        fh.write(f"Python {platform.python_version()} ({platform.python_implementation()})\n"
                 f"OS {platform.platform()}\nCPU cores {os.cpu_count()}\n"
                 f"Timer time.perf_counter, GC disabled while timing, seeds fixed in bench.py\n")
    t0 = time.time()
    exp_datasets()
    exp_degenerate()
    exp_memory_and_compares()
    exp_scaling()
    exp_mix()
    print("done in", round(time.time() - t0), "s")
