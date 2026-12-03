"""Shared input validation (kept separate from algorithm logic).

Validation rules (V1-V3) used by every implementation:
  V1  A key must be an int or float (bool and NaN are rejected, NaN breaks ordering).
  V2  k must be an int (bool rejected) with 1 <= k <= current size, else IndexError.
  V3  Deleting a value that is not present is not an error: it returns False.
"""
import math


def check_key(key):
    if isinstance(key, bool) or not isinstance(key, (int, float)):
        raise TypeError(f"key must be int or float, got {type(key).__name__}")
    if isinstance(key, float) and math.isnan(key):
        raise ValueError("key must not be NaN")
    return key


def check_k(k, size):
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError(f"k must be an int, got {type(k).__name__}")
    if not 1 <= k <= size:
        raise IndexError(f"k={k} out of range for size {size} (valid: 1..{size})")
    return k
