from __future__ import annotations

import numpy as np
import pandas as pd


def generate_synthetic_features(cfg: dict, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    s_cfg = cfg["synthetic"]
    rng = np.random.default_rng(seed)

    n_stops = int(s_cfg["n_stops"])
    n_districts = int(s_cfg["n_districts"])

    # District centers
    centers = rng.uniform(0.1, 0.9, size=(n_districts, 2))
    district_pop = rng.integers(s_cfg["pop_min"], s_cfg["pop_max"], size=n_districts)

    # Assign districts
    district = rng.integers(0, n_districts, size=n_stops)
    sigma = float(s_cfg["noise_sigma"])
    coords = centers[district] + rng.normal(scale=sigma, size=(n_stops, 2))
    coords = np.clip(coords, 0.0, 1.0)

    # Noise hotspots
    n_hot = int(s_cfg["noise_hotspots"])
    hot = rng.uniform(0.1, 0.9, size=(n_hot, 2))

    # Compute noise as distance to hotspots
    dists = np.linalg.norm(coords[:, None, :] - hot[None, :, :], axis=2)
    noise = 50 + 28 * np.exp(- (dists ** 2) / (2 * (sigma ** 2)))
    noise_lden = noise.max(axis=1) + rng.normal(0, 1.5, size=n_stops)
    noise_lnight = noise_lden - rng.uniform(4, 8, size=n_stops)

    # Population weight (proxy)
    pop_weight = district_pop[district] * rng.uniform(0.0008, 0.0016, size=n_stops)

    # Cost model
    cost_base = float(s_cfg["cost_base"])
    cost_spread = float(s_cfg["cost_spread"])
    cost = cost_base + rng.uniform(0, 1, size=n_stops) * cost_spread

    df = pd.DataFrame(
        {
            "stop_id": [f"S{i:04d}" for i in range(n_stops)],
            "x": coords[:, 0],
            "y": coords[:, 1],
            "district_id": district,
            "noise_lden": noise_lden,
            "noise_lnight": noise_lnight,
            "pop_weight": pop_weight,
            "cost": cost,
        }
    )

    return df, district_pop
