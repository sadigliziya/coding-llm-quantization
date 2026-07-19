"""pass@k, unbiased estimator from Chen et al. 2021."""
from __future__ import annotations

from math import comb
from statistics import mean


def pass_at_k(n: int, c: int, k: int) -> float:
    """pass@k = 1 - C(n-c, k) / C(n, k), for c of n samples passing."""
    if k > n:
        raise ValueError("k must be <= n")
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def aggregate_pass_at_k(per_problem: list[tuple[int, int]], k: int) -> float:
    """Mean pass@k over problems, each given as (n, c)."""
    if not per_problem:
        return 0.0
    return mean(pass_at_k(n, c, k) for n, c in per_problem)
