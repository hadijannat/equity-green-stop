from __future__ import annotations

import numpy as np

from equity_green_stop.utils.math import gini
from equity_green_stop.optimization.problem import ProblemData, evaluate_solution, repair_solution


def make_fairswap_operator(
    data: ProblemData,
    equity_metric: str,
    n_swaps: int,
    rng: np.random.Generator,
    w_eq: float = 0.6,
    w_imp: float = 0.4,
):
    district_ids = np.unique(data.district)

    def _fairswap(x: np.ndarray, _rng: np.random.Generator) -> np.ndarray:
        x = x.copy().astype(int)
        base_f1, base_f2 = evaluate_solution(x, data, equity_metric)
        base_impact = -base_f1

        for _ in range(n_swaps):
            # Compute district benefit
            benefit = np.bincount(
                data.district,
                weights=x * data.impact,
                minlength=data.district_pop.size,
            ).astype(float)
            denom = np.where(data.district_pop > 0, data.district_pop, 1.0)
            norm_benefit = benefit / denom

            deficit = int(np.argmin(norm_benefit))
            surplus = int(np.argmax(norm_benefit))

            add_candidates = np.where((data.district == deficit) & (x == 0))[0]
            remove_candidates = np.where((data.district == surplus) & (x == 1))[0]
            if add_candidates.size == 0 or remove_candidates.size == 0:
                break

            add_scores = data.impact[add_candidates] / np.maximum(data.cost[add_candidates], 1.0)
            rem_scores = data.impact[remove_candidates] / np.maximum(data.cost[remove_candidates], 1.0)
            add_idx = add_candidates[np.argmax(add_scores)]
            rem_idx = remove_candidates[np.argmin(rem_scores)]

            x_try = x.copy()
            x_try[add_idx] = 1
            x_try[rem_idx] = 0
            x_try = repair_solution(x_try, data, rng)

            f1_new, f2_new = evaluate_solution(x_try, data, equity_metric)
            imp_new = -f1_new

            if equity_metric == "maximin":
                eq_gain = (f2_new - base_f2)  # f2 is negative of min, smaller is better
                eq_gain = -eq_gain
            else:
                eq_gain = base_f2 - f2_new

            imp_gain = (imp_new - base_impact) / (base_impact + 1e-9)
            score = w_eq * eq_gain + w_imp * imp_gain

            if score > 0:
                x = x_try
                base_f1, base_f2 = f1_new, f2_new
                base_impact = imp_new

        return x

    return _fairswap
