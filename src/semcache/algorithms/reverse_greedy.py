import numpy as np


def compute_loss(
    selected_indices: list[int],
    p: np.ndarray,
    c: np.ndarray,
    dist_matrix: np.ndarray,
) -> float:
    """
    Expected total cost for cache subset `selected_indices`.
    - p: (m,) arrival probabilities
    - c: (m,) serving costs
    - dist_matrix: (m, m) pairwise mismatch costs d(q_i, q_j)
    """
    if not selected_indices:
        return float(np.sum(p * c))
    min_d = dist_matrix[:, selected_indices].min(axis=1)
    return float(np.sum(p * np.minimum(c, min_d)))


def reverse_greedy(
    p: np.ndarray,
    c: np.ndarray,
    dist_matrix: np.ndarray,
    k: int,
) -> list[int]:
    """
    Algorithm 1: Reverse_Greedy.
    Iteratively removes the least beneficial query from M until |M| == k.

    Uses pre-sorted effective distances and incremental top-2 active neighbor
    tracking for O(m^2 log m) total time instead of brute-force re-evaluation.
    """
    m = len(p)
    if k >= m:
        return list(range(m))
    if k <= 0:
        return []

    # Effective serving cost for query i when j is in the cache: min(c[i], d(i, j))
    eff = np.minimum(dist_matrix, c[:, None])
    order = np.argsort(eff, axis=1, kind="stable")

    is_active = np.ones(m, dtype=bool)
    row_idx = np.arange(m)

    # For each query i, track pointers to its 1st and 2nd best active cache elements
    ptr1 = np.zeros(m, dtype=np.intp)
    ptr2 = np.ones(m, dtype=np.intp)
    best_j = order[row_idx, ptr1].copy()
    second_j = order[row_idx, ptr2].copy()
    best_val = eff[row_idx, best_j].copy()
    second_val = eff[row_idx, second_j].copy()

    n_active = m
    while n_active > k:
        deltas = p * (second_val - best_val)
        marginal = np.bincount(best_j, weights=deltas, minlength=m)
        marginal[~is_active] = np.inf
        remove_j = int(np.argmin(marginal))

        is_active[remove_j] = False
        n_active -= 1
        if n_active <= k:
            break

        # Update rows whose best active neighbor was removed
        need_best = np.flatnonzero(best_j == remove_j)
        for i in need_best:
            j1 = second_j[i]
            best_j[i] = j1
            best_val[i] = second_val[i]
            p2 = ptr2[i] + 1
            while not is_active[order[i, p2]]:
                p2 += 1
            ptr2[i] = p2
            j2 = order[i, p2]
            second_j[i] = j2
            second_val[i] = eff[i, j2]

        # Update rows whose second-best active neighbor was removed
        need_second = np.flatnonzero(second_j == remove_j)
        for i in need_second:
            p2 = ptr2[i] + 1
            while not is_active[order[i, p2]]:
                p2 += 1
            ptr2[i] = p2
            j2 = order[i, p2]
            second_j[i] = j2
            second_val[i] = eff[i, j2]

    return np.flatnonzero(is_active).tolist()
