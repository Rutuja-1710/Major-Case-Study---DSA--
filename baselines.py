"""Baselines with the same interface as OrderStatisticTree.

SortPerQuery     the literal baseline from the case: keep an unsorted list and sort a copy
                 on every kth / rank query.  insert O(1), delete O(n), queries O(n log n).
SortedListBisect an alternative: keep the list sorted (bisect.insort).  Queries are O(log n)
                 / O(1); updates are O(n) element shifts, but done by a fast C memmove.
"""
from bisect import bisect_left, insort
from common import check_key, check_k


class SortPerQuery:
    def __init__(self):
        self.a = []

    def __len__(self):
        return len(self.a)

    def insert(self, key):
        self.a.append(check_key(key))

    def delete(self, key):
        check_key(key)
        try:
            self.a.remove(key)
            return True
        except ValueError:
            return False

    def kth(self, k):
        check_k(k, len(self.a))
        return sorted(self.a)[k - 1]

    def rank(self, key):
        check_key(key)
        return bisect_left(sorted(self.a), key) + 1


class SortedListBisect:
    def __init__(self):
        self.a = []

    def __len__(self):
        return len(self.a)

    def insert(self, key):
        insort(self.a, check_key(key))

    def delete(self, key):
        check_key(key)
        i = bisect_left(self.a, key)
        if i < len(self.a) and self.a[i] == key:
            del self.a[i]
            return True
        return False

    def kth(self, k):
        check_k(k, len(self.a))
        return self.a[k - 1]

    def rank(self, key):
        return bisect_left(self.a, check_key(key)) + 1


class Oracle:
    """Deliberately naive and independent: counts with a linear scan, no bisect, no sorting
    helper shared with the code under test.  Used only by the tests."""
    def __init__(self):
        self.a = []

    def insert(self, key):
        self.a.append(key)

    def delete(self, key):
        if key in self.a:
            self.a.remove(key)
            return True
        return False

    def kth(self, k):
        s = sorted(self.a)
        return s[k - 1]

    def rank(self, key):
        return 1 + sum(1 for v in self.a if v < key)
