from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from equity_green_stop.utils.math import gini


@dataclass
class ProblemData:
    impact: np.ndarray
    cost: np.ndarray
    district: np.ndarray
    district_pop: np.ndarray
    k_min: int
    k_max: int
    budget: float


def evaluate_solution(x: np.ndarray, data: ProblemData, equity_metric: str) -> tuple[float, float]:
    """Return objectives (f1, f2) for minimization."""
    x = x.astype(float)
    impact_sum = float(np.dot(x, data.impact))

    # District benefit normalized by population
    benefit = np.bincount(
        data.district,
        weights=x * data.impact,
        minlength=data.district_pop.size,
    ).astype(float)
    denom = np.where(data.district_pop > 0, data.district_pop, 1.0)
    norm_benefit = benefit / denom

    if equity_metric == "maximin":
        f2 = -float(np.min(norm_benefit))
    else:
        f2 = float(gini(norm_benefit))

    f1 = -impact_sum
    return f1, f2


def is_feasible(x: np.ndarray, data: ProblemData) -> bool:
    n_selected = int(np.sum(x))
    if n_selected < data.k_min or n_selected > data.k_max:
        return False
    if float(np.dot(x, data.cost)) > data.budget + 1e-6:
        return False
    return True


def repair_solution(x: np.ndarray, data: ProblemData, rng: np.random.Generator) -> np.ndarray:
    """Repair to satisfy k bounds and budget."""
    x = x.copy().astype(int)
    n = x.size

    # Ensure k bounds
    n_selected = int(np.sum(x))
    if n_selected < data.k_min:
        need = data.k_min - n_selected
        candidates = np.where(x == 0)[0]
        if candidates.size > 0:
            add = rng.choice(candidates, size=min(need, candidates.size), replace=False)
            x[add] = 1
    elif n_selected > data.k_max:
        remove = n_selected - data.k_max
        candidates = np.where(x == 1)[0]
        if candidates.size > 0:
            # remove by lowest impact per cost
            ratio = data.impact[candidates] / np.maximum(data.cost[candidates], 1.0)
            order = candidates[np.argsort(ratio)]
            x[order[:remove]] = 0

    # Budget repair: remove least efficient until under budget
    cost = float(np.dot(x, data.cost))
    if cost > data.budget:
        candidates = np.where(x == 1)[0]
        if candidates.size > 0:
            ratio = data.impact[candidates] / np.maximum(data.cost[candidates], 1.0)
            order = candidates[np.argsort(ratio)]
            i = 0
            while cost > data.budget and i < order.size:
                x[order[i]] = 0
                cost = float(np.dot(x, data.cost))
                i += 1

    # If still below k_min after removals, add best ratio
    n_selected = int(np.sum(x))
    if n_selected < data.k_min:
        need = data.k_min - n_selected
        candidates = np.where(x == 0)[0]
        if candidates.size > 0:
            ratio = data.impact[candidates] / np.maximum(data.cost[candidates], 1.0)
            order = candidates[np.argsort(-ratio)]
            for idx in order[:need]:
                x[idx] = 1
                if float(np.dot(x, data.cost)) > data.budget:
                    x[idx] = 0
    return x
