"""Order-statistic tree: an AVL tree augmented with subtree sizes.

Representation
  * Each node stores a distinct key, its multiplicity `cnt` (so duplicates do not
    make the tree deeper), `size` = total multiplicity in its subtree, and `height`.
  * size(node) = size(left) + cnt(node) + size(right)          (invariant I2)

Query semantics (multiset)
  kth(k)      k-th smallest element, 1-indexed, duplicates counted.  O(log n)
  rank(x)     1 + number of stored elements strictly smaller than x.  O(log n)
              (for a stored x this is the position of its first copy;
               for an absent x it is the position where x would be inserted)
  insert(x)   O(log n)
  delete(x)   removes ONE copy of x, returns True/False.  O(log n)

`visits` counts nodes touched (an operation count independent of machine speed).
Set balanced=False to disable rotations (used only to demonstrate the failure case).
"""
from common import check_key, check_k


class Node:
    __slots__ = ("key", "cnt", "size", "height", "left", "right")

    def __init__(self, key):
        self.key = key
        self.cnt = 1
        self.size = 1
        self.height = 1
        self.left = None
        self.right = None


def _size(n):
    return n.size if n else 0


def _height(n):
    return n.height if n else 0


def _update(n):
    n.size = _size(n.left) + n.cnt + _size(n.right)
    lh, rh = _height(n.left), _height(n.right)
    n.height = 1 + (lh if lh > rh else rh)


def _rotate_right(y):
    x = y.left
    y.left = x.right
    x.right = y
    _update(y)          # child first, then the new root of the subtree
    _update(x)
    return x


def _rotate_left(x):
    y = x.right
    x.right = y.left
    y.left = x
    _update(x)
    _update(y)
    return y


class OrderStatisticTree:
    def __init__(self, balanced=True):
        self.root = None
        self.balanced = balanced
        self.visits = 0
        self._removed = False

    def __len__(self):
        return _size(self.root)

    def height(self):
        return _height(self.root)

    # ---------------------------------------------------------------- rebalance
    def _rebalance(self, n):
        _update(n)
        if not self.balanced:
            return n
        b = _height(n.left) - _height(n.right)
        if b > 1:
            if _height(n.left.left) < _height(n.left.right):
                n.left = _rotate_left(n.left)
            return _rotate_right(n)
        if b < -1:
            if _height(n.right.right) < _height(n.right.left):
                n.right = _rotate_right(n.right)
            return _rotate_left(n)
        return n

    # ------------------------------------------------------------------- insert
    def insert(self, key):
        check_key(key)
        self.root = self._insert(self.root, key)

    def _insert(self, n, key):
        self.visits += 1
        if n is None:
            return Node(key)
        if key < n.key:
            n.left = self._insert(n.left, key)
        elif key > n.key:
            n.right = self._insert(n.right, key)
        else:
            n.cnt += 1
        return self._rebalance(n)

    # ------------------------------------------------------------------- delete
    def delete(self, key):
        check_key(key)
        self._removed = False
        self.root = self._delete(self.root, key)
        return self._removed

    def _delete(self, n, key):
        if n is None:
            return None
        self.visits += 1
        if key < n.key:
            n.left = self._delete(n.left, key)
        elif key > n.key:
            n.right = self._delete(n.right, key)
        else:
            self._removed = True
            if n.cnt > 1:                      # repeated value: just drop one copy
                n.cnt -= 1
            elif n.left is None:
                return n.right
            elif n.right is None:
                return n.left
            else:                              # two children: replace by successor
                s = n.right
                while s.left is not None:
                    s = s.left
                n.key, n.cnt = s.key, s.cnt
                n.right = self._delete_min(n.right)
        return self._rebalance(n)

    def _delete_min(self, n):
        self.visits += 1
        if n.left is None:
            return n.right
        n.left = self._delete_min(n.left)
        return self._rebalance(n)

    # ------------------------------------------------------------------ queries
    def kth(self, k):
        check_k(k, len(self))
        n = self.root
        while True:
            self.visits += 1
            ls = _size(n.left)
            if k <= ls:
                n = n.left
            elif k <= ls + n.cnt:
                return n.key
            else:
                k -= ls + n.cnt
                n = n.right

    def count_less(self, key):
        check_key(key)
        r, n = 0, self.root
        while n is not None:
            self.visits += 1
            if key < n.key:
                n = n.left
            elif key > n.key:
                r += _size(n.left) + n.cnt
                n = n.right
            else:
                r += _size(n.left)
                break
        return r

    def rank(self, key):
        return self.count_less(key) + 1

    # --------------------------------------------------------- testing support
    def to_sorted_list(self):
        out = []
        stack, n = [], self.root
        while stack or n:
            while n:
                stack.append(n)
                n = n.left
            n = stack.pop()
            out.extend([n.key] * n.cnt)
            n = n.right
        return out

    def check_invariants(self):
        """I1 BST order, I2 size metadata, I3 height metadata + AVL balance, I4 cnt >= 1."""
        def walk(n, lo, hi):
            if n is None:
                return 0, 0
            assert n.cnt >= 1, "I4 violated: cnt < 1"
            assert (lo is None or n.key > lo) and (hi is None or n.key < hi), "I1 violated: BST order"
            ls, lh = walk(n.left, lo, n.key)
            rs, rh = walk(n.right, n.key, hi)
            assert n.size == ls + n.cnt + rs, f"I2 violated at key {n.key}: size {n.size} != {ls + n.cnt + rs}"
            assert n.height == 1 + max(lh, rh), f"I3 violated at key {n.key}: stale height"
            if self.balanced:
                assert abs(lh - rh) <= 1, f"I3 violated at key {n.key}: balance {lh - rh}"
            return n.size, n.height
        walk(self.root, None, None)
        return True
