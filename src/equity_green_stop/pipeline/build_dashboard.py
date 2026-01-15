from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pyproj import Transformer

from equity_green_stop.utils.config import load_config
from equity_green_stop.utils.math import nondominated

ROOT = Path(__file__).resolve().parents[3]


def _compute_impact(features: pd.DataFrame, cfg: dict) -> np.ndarray:
    obj = cfg["objectives"]
    thr = float(obj["lden_threshold"])
    lnight_w = float(obj["lnight_weight"])
    lden = features["noise_lden"].to_numpy()
    lnight = features["noise_lnight"].to_numpy()
    g = np.maximum(0.0, lden - thr) + lnight_w * np.maximum(0.0, lnight - (thr - 5))
    return g * features["pop_weight"].to_numpy()


def _knee_solution(F: np.ndarray) -> int:
    mins = F.min(axis=0)
    maxs = F.max(axis=0)
    Fn = (F - mins) / (maxs - mins + 1e-9)
    return int(np.linalg.norm(Fn, axis=1).argmin())


def _nondominated_indices(F: np.ndarray) -> np.ndarray:
    if F.size == 0:
        return np.array([], dtype=int)
    less_equal = (F[:, None, :] <= F[None, :, :]).all(axis=2)
    less = (F[:, None, :] < F[None, :, :]).any(axis=2)
    dominates = less_equal & less
    mask = ~dominates.any(axis=0)
    return np.where(mask)[0]


def _load_XF(run_dir: Path, algo: str, tag: str | None) -> tuple[np.ndarray, np.ndarray]:
    if tag:
        files = sorted(run_dir.glob(f"{algo}_{tag}_seed*.npz"))
    else:
        files = sorted(run_dir.glob(f"{algo}_seed*.npz"))
    Xs = []
    Fs = []
    for p in files:
        data = np.load(p)
        Xs.append(data["X"])
        Fs.append(data["F"])
    if not Xs:
        raise FileNotFoundError(f"No runs found for {algo} ({tag})")
    return np.vstack(Xs), np.vstack(Fs)


def _pareto_points(F: np.ndarray) -> list[dict[str, float]]:
    Fnd = nondominated(F)
    impact = -Fnd[:, 0]
    gini = Fnd[:, 1]
    return [
        {"impact": float(i), "gini": float(g)} for i, g in zip(impact, gini)
    ]


def _equity_distribution(features: pd.DataFrame, impact: np.ndarray, x: np.ndarray) -> dict[str, Any]:
    district = features["district_id"].to_numpy().astype(int)
    district_pop = features.groupby("district_id")["pop_weight"].sum().to_numpy()
    benefit = np.bincount(district, weights=x * impact, minlength=district_pop.size)
    norm = np.where(district_pop > 0, benefit / district_pop, 0.0)
    return {
        "districts": [int(i) for i in range(len(norm))],
        "values": [float(v) for v in norm],
    }


def _to_latlon(features: pd.DataFrame, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    transformer = Transformer.from_crs(cfg["crs_analysis"], "EPSG:4326", always_xy=True)
    lon, lat = transformer.transform(features["x"].to_numpy(), features["y"].to_numpy())
    return np.array(lat), np.array(lon)


def build_dashboard(config_path: str, run_tag: str) -> dict:
    cfg = load_config(config_path)
    run_dir = ROOT / "data" / "results" / "runs"
    report_dir = ROOT / "data" / "results" / "reports"

    features_path = ROOT / "data" / "features" / f"stops_{run_tag}.csv"
    if not features_path.exists():
        raise FileNotFoundError(features_path)

    features = pd.read_csv(features_path)
    impact = _compute_impact(features, cfg)
    lat, lon = _to_latlon(features, cfg)

    algo_knee = cfg.get("reporting", {}).get("knee_algo", "hv_fairswap")
    if algo_knee not in ["hv_fairswap", "nsga2", "greedy_noise", "greedy_equity", "random"]:
        algo_knee = "hv_fairswap"

    X, F = _load_XF(run_dir, algo_knee, run_tag)
    nd_idx = _nondominated_indices(F)
    Fnd = F[nd_idx]
    knee_local = _knee_solution(Fnd)
    knee_idx = nd_idx[knee_local]
    x_knee = X[knee_idx]

    cost = features["cost"].to_numpy()
    budget_used = float(np.dot(x_knee, cost))

    pareto = {}
    for algo in cfg["optimization"]["algorithms"]:
        try:
            _, F_a = _load_XF(run_dir, algo, run_tag)
        except FileNotFoundError:
            continue
        pareto[algo] = _pareto_points(F_a)

    hv_csv = report_dir / f"hypervolume_{run_tag}.csv"
    hv_df = pd.read_csv(hv_csv) if hv_csv.exists() else pd.DataFrame()

    front_csv = report_dir / f"front_stats_{run_tag}.csv"
    front_df = pd.read_csv(front_csv) if front_csv.exists() else pd.DataFrame()

    data = {
        "meta": {
            "run_tag": run_tag,
            "city": cfg.get("city", ""),
            "n_stops": int(features.shape[0]),
            "n_districts": int(features["district_id"].max() + 1),
            "algo_knee": algo_knee,
            "budget": float(cfg["optimization"]["budget_eur"]),
            "k_min": int(cfg["optimization"]["k_min"]),
            "k_max": int(cfg["optimization"]["k_max"]),
        },
        "pareto": pareto,
        "knee": {
            "impact": float(-F[knee_idx, 0]),
            "gini": float(F[knee_idx, 1]),
            "n_selected": int(x_knee.sum()),
            "budget_used": budget_used,
        },
        "equity": _equity_distribution(features, impact, x_knee),
        "stops": [
            {
                "lat": float(la),
                "lon": float(lo),
                "selected": bool(sel),
                "district": int(d),
                "impact": float(imp),
            }
            for la, lo, sel, d, imp in zip(lat, lon, x_knee, features["district_id"], impact)
        ],
        "hypervolume": hv_df.to_dict(orient="records"),
        "front_stats": front_df.to_dict(orient="records"),
    }

    return data


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--out-json", default="web/dashboard_data.json")
    parser.add_argument("--out-js", default="web/data.js")
    args = parser.parse_args()

    data = build_dashboard(args.config, args.run_tag)
    out_json = Path(args.out_json)
    out_json.write_text(json.dumps(data, indent=2), encoding="utf-8")

    out_js = Path(args.out_js)
    out_js.write_text(
        "window.DASHBOARD_DATA = " + json.dumps(data) + ";\n",
        encoding="utf-8",
    )
    print(f"wrote {out_json} and {out_js}")


if __name__ == "__main__":
    main()
