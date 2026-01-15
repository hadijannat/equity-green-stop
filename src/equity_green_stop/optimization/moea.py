from __future__ import annotations

import numpy as np

from equity_green_stop.utils.math import fast_non_dominated_sort, crowding_distance
from equity_green_stop.optimization.problem import evaluate_solution, repair_solution, ProblemData


def initialize_population(rng: np.random.Generator, data: ProblemData, size: int) -> np.ndarray:
    n = data.impact.size
    pop = np.zeros((size, n), dtype=int)
    for i in range(size):
        k = rng.integers(data.k_min, data.k_max + 1)
        idx = rng.choice(n, size=k, replace=False)
        x = np.zeros(n, dtype=int)
        x[idx] = 1
        x = repair_solution(x, data, rng)
        pop[i] = x
    return pop


def tournament_select(rng: np.random.Generator, ranks: np.ndarray, crowd: np.ndarray, k: int = 2) -> int:
    cand = rng.choice(ranks.size, size=k, replace=False)
    best = cand[0]
    for c in cand[1:]:
        if ranks[c] < ranks[best]:
            best = c
        elif ranks[c] == ranks[best] and crowd[c] > crowd[best]:
            best = c
    return best


def uniform_crossover(rng: np.random.Generator, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mask = rng.random(a.size) < 0.5
    c1 = np.where(mask, a, b).astype(int)
    c2 = np.where(mask, b, a).astype(int)
    return c1, c2


def mutate(rng: np.random.Generator, x: np.ndarray, rate: float) -> np.ndarray:
    mask = rng.random(x.size) < rate
    x = x.copy()
    x[mask] = 1 - x[mask]
    return x


def evaluate_population(pop: np.ndarray, data: ProblemData, equity_metric: str) -> np.ndarray:
    F = np.zeros((pop.shape[0], 2), dtype=float)
    for i, x in enumerate(pop):
        F[i] = evaluate_solution(x, data, equity_metric)
    return F


def nsga2_select(pop: np.ndarray, F: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    fronts = fast_non_dominated_sort(F)
    selected = []
    for front in fronts:
        if len(selected) + front.size <= size:
            selected.append(front)
        else:
            # crowding selection
            crowd = crowding_distance(F[front])
            order = np.argsort(-crowd)
            remain = size - len(selected)
            selected.append(front[order[:remain]])
            break
    idx = np.concatenate(selected)
    return pop[idx], F[idx]


def run_nsga2(
    rng: np.random.Generator,
    data: ProblemData,
    equity_metric: str,
    population_size: int,
    generations: int,
    crossover_rate: float,
    mutation_rate: float,
    local_search_cb=None,
    local_search_every: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    pop = initialize_population(rng, data, population_size)
    F = evaluate_population(pop, data, equity_metric)

    for gen in range(generations):
        fronts = fast_non_dominated_sort(F)
        ranks = np.zeros(pop.shape[0], dtype=int)
        for i, front in enumerate(fronts):
            ranks[front] = i
        crowd = np.zeros(pop.shape[0], dtype=float)
        for front in fronts:
            crowd[front] = crowding_distance(F[front])

        offspring = []
        while len(offspring) < population_size:
            p1 = pop[tournament_select(rng, ranks, crowd)]
            p2 = pop[tournament_select(rng, ranks, crowd)]
            if rng.random() < crossover_rate:
                c1, c2 = uniform_crossover(rng, p1, p2)
            else:
                c1, c2 = p1.copy(), p2.copy()
            c1 = mutate(rng, c1, mutation_rate)
            c2 = mutate(rng, c2, mutation_rate)
            c1 = repair_solution(c1, data, rng)
            c2 = repair_solution(c2, data, rng)
            offspring.append(c1)
            if len(offspring) < population_size:
                offspring.append(c2)

        offspring = np.array(offspring, dtype=int)

        if local_search_cb and local_search_every > 0 and (gen + 1) % local_search_every == 0:
            for i in range(offspring.shape[0]):
                offspring[i] = local_search_cb(offspring[i], rng)

        F_off = evaluate_population(offspring, data, equity_metric)
        combined = np.vstack([pop, offspring])
        F_combined = np.vstack([F, F_off])
        pop, F = nsga2_select(combined, F_combined, population_size)

    return pop, F
