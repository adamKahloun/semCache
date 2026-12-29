import math
import numpy as np
from .reverse_greedy import reverse_greedy


def cucb_sc(
    dataset: list[tuple[int, float | None]],
    m: int,
    dist_matrix: np.ndarray,
    k: int,
    delta: float = 0.05,
    c_max: float = 1.0,
) -> tuple[list[int], np.ndarray, np.ndarray]:
    """
    Algorithm 2: CUCB-SC (offline learning from historical logs).
    `dataset`: list of (query_idx, observed_cost_or_None).
               `None` indicates a cache hit (no cost feedback observed).
    Returns: (selected_cache_indices, p_hat, c_ucb)
    """
    n = len(dataset)
    assert n > 0, "Offline dataset cannot be empty."

    n_p = np.zeros(m, dtype=np.float64)
    n_c = np.zeros(m, dtype=np.float64)
    cost_sum = np.zeros(m, dtype=np.float64)

    for q_idx, obs_cost in dataset:
        n_p[q_idx] += 1.0
        if obs_cost is not None:
            n_c[q_idx] += 1.0
            cost_sum[q_idx] += obs_cost

    p_hat = n_p / n
    bonus_num = math.log((6.0 * m * n) / delta)

    c_ucb = np.full(m, c_max, dtype=np.float64)
    for q in range(m):
        if n_c[q] > 0:
            c_hat = cost_sum[q] / n_c[q]
            c_ucb[q] = min(c_max, c_hat + math.sqrt(bonus_num / (2.0 * n_c[q])))

    selected = reverse_greedy(p_hat, c_ucb, dist_matrix, k)
    return selected, p_hat, c_ucb
