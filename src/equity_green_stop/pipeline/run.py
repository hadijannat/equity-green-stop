from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pandas as pd

from equity_green_stop.utils.config import load_config
from equity_green_stop.utils.math import hypervolume_2d, nondominated
from equity_green_stop.optimization.problem import ProblemData, evaluate_solution, repair_solution
from equity_green_stop.optimization.moea import run_nsga2
from equity_green_stop.optimization.hv_fairswap import make_fairswap_operator
from equity_green_stop.pipeline.synthetic import generate_synthetic_features
from equity_green_stop.pipeline.real_data import build_real_features
from equity_green_stop.pipeline.analysis import analyze


ROOT = Path(__file__).resolve().parents[3]


def compute_impact(df: pd.DataFrame, cfg: dict) -> np.ndarray:
    obj = cfg["objectives"]
    thr = float(obj["lden_threshold"])
    lnight_w = float(obj["lnight_weight"])
    impact_scale = float(obj["impact_scale"])
    lden = df["noise_lden"].to_numpy()
    lnight = df["noise_lnight"].to_numpy()
    g = np.maximum(0.0, lden - thr) + lnight_w * np.maximum(0.0, lnight - (thr - 5))
    impact = g * df["pop_weight"].to_numpy() * impact_scale
    return impact


def build_problem(df: pd.DataFrame, district_pop: np.ndarray, cfg: dict) -> ProblemData:
    opt = cfg["optimization"]
    impact = compute_impact(df, cfg)
    cost = df["cost"].to_numpy()
    district = df["district_id"].to_numpy().astype(int)
    return ProblemData(
        impact=impact,
        cost=cost,
        district=district,
        district_pop=district_pop.astype(float),
        k_min=int(opt["k_min"]),
        k_max=int(opt["k_max"]),
        budget=float(opt["budget_eur"]),
    )


def random_feasible(rng: np.random.Generator, data: ProblemData, n_samples: int) -> np.ndarray:
    n = data.impact.size
    X = np.zeros((n_samples, n), dtype=int)
    for i in range(n_samples):
        k = rng.integers(data.k_min, data.k_max + 1)
        idx = rng.choice(n, size=k, replace=False)
        x = np.zeros(n, dtype=int)
        x[idx] = 1
        x = repair_solution(x, data, rng)
        X[i] = x
    return X


def greedy_noise(rng: np.random.Generator, data: ProblemData, n_samples: int) -> np.ndarray:
    n = data.impact.size
    ratio = data.impact / np.maximum(data.cost, 1.0)
    base_order = np.argsort(-ratio)
    X = np.zeros((n_samples, n), dtype=int)
    for i in range(n_samples):
        order = base_order.copy()
        # slight randomization for diversity
        jitter = rng.normal(0, 0.02, size=order.size)
        order = order[np.argsort(-(ratio[order] + jitter))]
        x = np.zeros(n, dtype=int)
        cost = 0.0
        for idx in order:
            if int(x.sum()) >= data.k_max:
                break
            if cost + data.cost[idx] <= data.budget:
                x[idx] = 1
                cost += data.cost[idx]
        x = repair_solution(x, data, rng)
        X[i] = x
    return X


def greedy_equity(rng: np.random.Generator, data: ProblemData, n_samples: int) -> np.ndarray:
    n = data.impact.size
    n_d = data.district_pop.size
    X = np.zeros((n_samples, n), dtype=int)
    for i in range(n_samples):
        x = np.zeros(n, dtype=int)
        benefit = np.zeros(n_d, dtype=float)
        cost = 0.0
        # Iterate until k_max or budget
        while int(x.sum()) < data.k_max:
            norm_benefit = benefit / np.where(data.district_pop > 0, data.district_pop, 1.0)
            target = int(np.argmin(norm_benefit))
            candidates = np.where((data.district == target) & (x == 0))[0]
            if candidates.size == 0:
                # fallback: global best ratio
                candidates = np.where(x == 0)[0]
            if candidates.size == 0:
                break
            ratio = data.impact[candidates] / np.maximum(data.cost[candidates], 1.0)
            pick = candidates[np.argmax(ratio)]
            if cost + data.cost[pick] > data.budget:
                break
            x[pick] = 1
            cost += data.cost[pick]
            benefit[target] += data.impact[pick]
            if int(x.sum()) >= data.k_min and rng.random() < 0.1:
                # small chance to stop early for diversity
                break
        x = repair_solution(x, data, rng)
        X[i] = x
    return X


def evaluate_set(X: np.ndarray, data: ProblemData, equity_metric: str) -> np.ndarray:
    F = np.zeros((X.shape[0], 2), dtype=float)
    for i, x in enumerate(X):
        F[i] = evaluate_solution(x, data, equity_metric)
    return F


def summarize_algorithms(all_F: dict[str, list[np.ndarray]]) -> dict:
    # Build reference point from union of all points
    union = np.vstack([f for runs in all_F.values() for f in runs])
    ref = (
        union[:, 0].max() + 0.1 * (union[:, 0].max() - union[:, 0].min() + 1e-9),
        union[:, 1].max() + 0.1 * (union[:, 1].max() - union[:, 1].min() + 1e-9),
    )
    summary = {
        "reference_point": {"f1": ref[0], "f2": ref[1]},
        "algorithms": {},
    }
    for name, runs in all_F.items():
        hvs = []
        for F in runs:
            hv = hypervolume_2d(F, ref)
            hvs.append(hv)
        summary["algorithms"][name] = {
            "hypervolume_mean": float(np.mean(hvs)),
            "hypervolume_std": float(np.std(hvs)),
            "n_runs": len(hvs),
        }
    return summary


def run(cfg_path: str) -> dict:
    cfg = load_config(cfg_path)
    report_cfg = cfg.get("reporting", {})
    report_tag = report_cfg.get("run_tag", "run")
    tag_filenames = bool(report_cfg.get("tag_filenames", False))
    out_features = ROOT / "data" / "features" / f"stops_{report_tag}.csv"
    out_results = ROOT / "data" / "results" / "runs"
    out_reports = ROOT / "data" / "results" / "reports"
    out_results.mkdir(parents=True, exist_ok=True)
    out_reports.mkdir(parents=True, exist_ok=True)

    seeds = int(cfg["optimization"]["n_seeds"])
    pop_size = int(cfg["optimization"]["population_size"])
    generations = int(cfg["optimization"]["generations"])
    crossover_rate = float(cfg["optimization"]["crossover_rate"])
    mutation_rate = float(cfg["optimization"]["mutation_rate"])
    local_every = int(cfg["optimization"]["local_search_every"])
    local_swaps = int(cfg["optimization"]["local_search_swaps"])
    equity_metric = cfg["equity"].get("metric", "gini")

    # Data
    source = cfg.get("data_source", "synthetic")
    if source == "real":
        artifacts = build_real_features(cfg)
        df = artifacts.features
        district_pop = artifacts.district_pop
    else:
        df, district_pop = generate_synthetic_features(cfg, cfg["synthetic"]["seed"])
    df.to_csv(out_features, index=False)
    data = build_problem(df, district_pop, cfg)

    all_F: dict[str, list[np.ndarray]] = {k: [] for k in cfg["optimization"]["algorithms"]}

    log_every = int(report_cfg.get("log_every_seed", 0))
    for seed in range(seeds):
        if log_every and seed % log_every == 0:
            print(f"[run] seed {seed}/{seeds - 1}")
        rng = np.random.default_rng(seed)
        suffix = f"_{report_tag}" if tag_filenames else ""

        if "random" in all_F:
            X = random_feasible(rng, data, pop_size)
            F = evaluate_set(X, data, equity_metric)
            np.savez(out_results / f"random{suffix}_seed{seed}.npz", X=X, F=F)
            all_F["random"].append(F)

        if "greedy_noise" in all_F:
            X = greedy_noise(rng, data, max(25, pop_size // 4))
            F = evaluate_set(X, data, equity_metric)
            np.savez(out_results / f"greedy_noise{suffix}_seed{seed}.npz", X=X, F=F)
            all_F["greedy_noise"].append(F)

        if "greedy_equity" in all_F:
            X = greedy_equity(rng, data, max(25, pop_size // 4))
            F = evaluate_set(X, data, equity_metric)
            np.savez(out_results / f"greedy_equity{suffix}_seed{seed}.npz", X=X, F=F)
            all_F["greedy_equity"].append(F)

        if "nsga2" in all_F:
            pop, F = run_nsga2(
                rng,
                data,
                equity_metric,
                population_size=pop_size,
                generations=generations,
                crossover_rate=crossover_rate,
                mutation_rate=mutation_rate,
            )
            np.savez(out_results / f"nsga2{suffix}_seed{seed}.npz", X=pop, F=F)
            all_F["nsga2"].append(F)

        if "hv_fairswap" in all_F:
            fairswap = make_fairswap_operator(
                data,
                equity_metric,
                n_swaps=local_swaps,
                rng=rng,
            )
            pop, F = run_nsga2(
                rng,
                data,
                equity_metric,
                population_size=pop_size,
                generations=generations,
                crossover_rate=crossover_rate,
                mutation_rate=mutation_rate,
                local_search_cb=fairswap,
                local_search_every=local_every,
            )
            np.savez(out_results / f"hv_fairswap{suffix}_seed{seed}.npz", X=pop, F=F)
            all_F["hv_fairswap"].append(F)

    summary = summarize_algorithms(all_F)
    out_json = out_reports / f"summary_{report_tag}.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if report_cfg.get("enable_stats"):
        match_tag = report_tag if tag_filenames else None
        analyze(
            report_tag,
            list(all_F.keys()),
            report_cfg.get("baseline_algo", "nsga2"),
            match_tag=match_tag,
            config_path=cfg_path,
        )
    return summary


if __name__ == "__main__":
    import sys

    cfg_path = sys.argv[1] if len(sys.argv) > 1 else "configs/aachen_synth.yaml"
    summary = run(cfg_path)
    print(json.dumps(summary, indent=2))
