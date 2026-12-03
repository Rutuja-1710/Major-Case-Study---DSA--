"""Reproducible tests.  Run:  python3 -m unittest -v test_ost
Every random test uses a fixed seed, so results are identical on every run."""
import math
import random
import unittest

from ost import OrderStatisticTree
from baselines import SortPerQuery, SortedListBisect, Oracle

IMPLS = [OrderStatisticTree, SortPerQuery, SortedListBisect]


def build(cls, values):
    s = cls()
    for v in values:
        s.insert(v)
    return s


class HandWorked(unittest.TestCase):
    """Dataset {5,3,8,3,9,1} -> sorted [1,3,3,5,8,9]  (worked by hand)."""
    DATA = [5, 3, 8, 3, 9, 1]

    def test_kth_and_rank(self):
        kth_expected = {1: 1, 2: 3, 3: 3, 4: 5, 5: 8, 6: 9}
        rank_expected = {0: 1, 1: 1, 3: 2, 4: 4, 5: 4, 9: 6, 10: 7}
        for cls in IMPLS:
            s = build(cls, self.DATA)
            for k, v in kth_expected.items():
                self.assertEqual(s.kth(k), v, f"{cls.__name__}.kth({k})")
            for x, r in rank_expected.items():
                self.assertEqual(s.rank(x), r, f"{cls.__name__}.rank({x})")

    def test_delete_one_copy(self):
        for cls in IMPLS:
            s = build(cls, self.DATA)
            self.assertTrue(s.delete(3))            # [1,3,5,8,9]
            self.assertEqual(s.kth(2), 3)
            self.assertEqual(s.kth(3), 5)
            self.assertTrue(s.delete(3))            # [1,5,8,9]
            self.assertEqual(s.kth(2), 5)
            self.assertFalse(s.delete(3))           # no copy left
            self.assertEqual(len(s), 4)


class EdgeCases(unittest.TestCase):
    def test_empty_structure(self):
        for cls in IMPLS:
            s = cls()
            with self.assertRaises(IndexError):
                s.kth(1)
            self.assertEqual(s.rank(42), 1)
            self.assertFalse(s.delete(42))
            self.assertEqual(len(s), 0)

    def test_k_out_of_bounds(self):
        for cls in IMPLS:
            s = build(cls, [10, 20, 30])
            for bad in (0, -1, 4, 10 ** 9):
                with self.assertRaises(IndexError, msg=f"{cls.__name__} k={bad}"):
                    s.kth(bad)
            for bad in (1.5, "2", None, True):
                with self.assertRaises(TypeError, msg=f"{cls.__name__} k={bad!r}"):
                    s.kth(bad)

    def test_invalid_keys(self):
        for cls in IMPLS:
            s = cls()
            for bad in (None, "7", [1], True, float("nan")):
                with self.assertRaises((TypeError, ValueError)):
                    s.insert(bad)
            self.assertEqual(len(s), 0)           # nothing was stored

    def test_single_element(self):
        for cls in IMPLS:
            s = build(cls, [7])
            self.assertEqual(s.kth(1), 7)
            self.assertEqual((s.rank(6), s.rank(7), s.rank(8)), (1, 1, 2))
            self.assertTrue(s.delete(7))
            self.assertEqual(len(s), 0)

    def test_all_equal_values(self):
        for cls in IMPLS:
            s = build(cls, [5] * 100)
            self.assertEqual({s.kth(k) for k in (1, 50, 100)}, {5})
            self.assertEqual(s.rank(5), 1)         # no smaller element
            self.assertEqual(s.rank(6), 101)
            for _ in range(100):
                self.assertTrue(s.delete(5))
            self.assertFalse(s.delete(5))

    def test_negative_and_float_keys(self):
        for cls in IMPLS:
            s = build(cls, [-3, 2.5, 0, -3, 1e9, -1e9])
            self.assertEqual([s.kth(k) for k in range(1, 7)], [-1e9, -3, -3, 0, 2.5, 1e9])


class TreeStructure(unittest.TestCase):
    def test_two_children_deletion(self):
        t = build(OrderStatisticTree, [50, 30, 70, 20, 40, 60, 80, 65])
        t.check_invariants()
        for victim in (50, 70, 30):                  # each has two children at some point
            self.assertTrue(t.delete(victim))
            t.check_invariants()
        self.assertEqual(t.to_sorted_list(), [20, 40, 60, 65, 80])
        self.assertEqual([t.kth(k) for k in range(1, 6)], [20, 40, 60, 65, 80])

    def test_two_children_with_duplicate_successor(self):
        """The successor node carries cnt=3; its multiplicity must move with it."""
        t = build(OrderStatisticTree, [10, 5, 20, 15, 15, 15, 30])
        t.check_invariants()
        self.assertTrue(t.delete(10))
        t.check_invariants()
        self.assertEqual(t.to_sorted_list(), [5, 15, 15, 15, 20, 30])

    def test_sizes_after_rotations(self):
        """Sorted insertion forces every kind of rotation; metadata must stay exact."""
        for order in (range(1, 1025), range(1024, 0, -1)):
            t = OrderStatisticTree()
            for v in order:
                t.insert(v)
                if v % 64 == 0:
                    t.check_invariants()
            t.check_invariants()
            self.assertLessEqual(t.height(), 1.4405 * math.log2(1026))   # AVL height bound
        zigzag = OrderStatisticTree()                # exercises double rotations (LR / RL)
        for v in (10, 30, 20, 5, 1, 3, 40, 50, 45):
            zigzag.insert(v)
            zigzag.check_invariants()

    def test_unbalanced_mode_keeps_sizes_correct(self):
        t = OrderStatisticTree(balanced=False)
        for v in range(1, 301):
            t.insert(v)
        t.check_invariants()
        self.assertEqual(t.height(), 300)            # degenerate, but still correct
        self.assertEqual(t.kth(150), 150)


class DifferentialRandom(unittest.TestCase):
    def run_case(self, seed, n_ops, key_range):
        rng = random.Random(seed)
        impls = [OrderStatisticTree(), SortPerQuery(), SortedListBisect()]
        oracle = Oracle()
        everything = impls + [oracle]
        for step in range(n_ops):
            r = rng.random()
            x = rng.randrange(key_range)
            if r < 0.35:
                for s in everything:
                    s.insert(x)
            elif r < 0.60:
                res = {s.delete(x) for s in everything}
                self.assertEqual(len(res), 1, f"delete({x}) disagreed at step {step}")
            elif r < 0.80:
                res = {s.rank(x) for s in everything}
                self.assertEqual(len(res), 1, f"rank({x}) disagreed at step {step}")
            else:
                n = len(oracle.a)
                if n:
                    k = rng.randint(1, n)
                    res = {s.kth(k) for s in everything}
                    self.assertEqual(len(res), 1, f"kth({k}) disagreed at step {step}")
            if step % 50 == 0:
                impls[0].check_invariants()
        impls[0].check_invariants()
        self.assertEqual(impls[0].to_sorted_list(), sorted(oracle.a))

    def test_many_duplicates(self):
        for seed in range(5):
            self.run_case(seed, 1500, key_range=15)

    def test_mostly_distinct(self):
        for seed in range(5, 10):
            self.run_case(seed, 1500, key_range=10 ** 6)

    def test_medium_range(self):
        for seed in range(10, 15):
            self.run_case(seed, 1500, key_range=300)


if __name__ == "__main__":
    unittest.main(verbosity=2)
