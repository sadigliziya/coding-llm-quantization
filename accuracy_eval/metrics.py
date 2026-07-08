"""
pass@k with the unbiased estimator from Chen et al. 2021 (the Codex paper):

    pass@k = 1 - C(n - c, k) / C(n, k)

where n = samples generated per problem, c = number that passed. With greedy
decoding you generate n=1 sample, so pass@1 is simply the fraction of problems
whose single sample passed. Dependency-free (uses math.comb).
"""
from __future__ import annotations

from math import comb
from statistics import mean


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased probability that at least one of k samples passes, given c of n did."""
    if k > n:
        raise ValueError("k must be <= n")
    if n - c < k:            # even the worst case guarantees a pass in the top-k
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def aggregate_pass_at_k(per_problem: list[tuple[int, int]], k: int) -> float:
    """per_problem = [(n, c), ...]; returns mean pass@k over all problems.

    Returns 0.0 for an empty problem set rather than raising, so an evaluation
    over zero problems degrades gracefully instead of crashing on mean([]).
    """
    if not per_problem:
        return 0.0
    return mean(pass_at_k(n, c, k) for n, c in per_problem)
