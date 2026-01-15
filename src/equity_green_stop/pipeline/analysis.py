from __future__ import annotations

import re
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from equity_green_stop.utils.math import hypervolume_2d, nondominated
from equity_green_stop.utils.config import load_config


ROOT = Path(__file__).resolve().parents[3]


def _run_files(run_dir: Path, algo: str, tag: str | None) -> dict[int, Path]:
    files = {}
    if tag:
        pattern = re.compile(rf"^{re.escape(algo)}_{re.escape(tag)}_seed(\d+)\.npz$")
    else:
        pattern = re.compile(rf"^{re.escape(algo)}_seed(\d+)\.npz$")
    for p in run_dir.iterdir():
        m = pattern.match(p.name)
        if m:
            files[int(m.group(1))] = p
    return files


def load_F(run_dir: Path, algo: str, tag: str | None) -> dict[int, np.ndarray]:
    files = _run_files(run_dir, algo, tag)
    out = {}
    for seed, path in files.items():
        data = np.load(path)
        out[seed] = data["F"]
    return out


def load_XF(run_dir: Path, algo: str, tag: str | None) -> list[tuple[np.ndarray, np.ndarray]]:
    files = _run_files(run_dir, algo, tag)
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for path in files.values():
        data = np.load(path)
        out.append((data["X"], data["F"]))
    return out


def nondominated_indices(F: np.ndarray) -> np.ndarray:
    if F.size == 0:
        return np.array([], dtype=int)
    less_equal = (F[:, None, :] <= F[None, :, :]).all(axis=2)
    less = (F[:, None, :] < F[None, :, :]).any(axis=2)
    dominates = less_equal & less
    mask = ~dominates.any(axis=0)
    return np.where(mask)[0]


def compute_reference_point(all_F: list[np.ndarray]) -> tuple[float, float]:
    union = np.vstack(all_F)
    return (
        union[:, 0].max() + 0.1 * (union[:, 0].max() - union[:, 0].min() + 1e-9),
        union[:, 1].max() + 0.1 * (union[:, 1].max() - union[:, 1].min() + 1e-9),
    )


def hypervolume_by_seed(run_dir: Path, algorithms: list[str], tag: str | None) -> tuple[pd.DataFrame, tuple[float, float]]:
    all_F = []
    runs = {}
    for algo in algorithms:
        runs[algo] = load_F(run_dir, algo, tag)
        for F in runs[algo].values():
            all_F.append(F)
    ref = compute_reference_point(all_F)

    rows = []
    for algo, by_seed in runs.items():
        for seed, F in by_seed.items():
            hv = hypervolume_2d(F, ref)
            rows.append({"algorithm": algo, "seed": seed, "hypervolume": hv})
    return pd.DataFrame(rows), ref


def front_stats(run_dir: Path, algorithms: list[str], tag: str | None) -> pd.DataFrame:
    rows = []
    for algo in algorithms:
        by_seed = load_F(run_dir, algo, tag)
        if not by_seed:
            continue
        F = np.vstack(list(by_seed.values()))
        Fnd = nondominated(F)
        impact = -Fnd[:, 0]
        gini = Fnd[:, 1]
        rows.append({
            "algorithm": algo,
            "n_points": int(Fnd.shape[0]),
            "impact_mean": float(impact.mean()),
            "impact_max": float(impact.max()),
            "gini_mean": float(gini.mean()),
            "gini_min": float(gini.min()),
        })
    return pd.DataFrame(rows)


def wilcoxon_tests(hv_df: pd.DataFrame, baseline: str) -> pd.DataFrame:
    rows = []
    base = hv_df[hv_df["algorithm"] == baseline].set_index("seed")
    for algo in hv_df["algorithm"].unique():
        if algo == baseline:
            continue
        other = hv_df[hv_df["algorithm"] == algo].set_index("seed")
        common = base.index.intersection(other.index)
        if common.empty:
            continue
        x = base.loc[common, "hypervolume"].to_numpy()
        y = other.loc[common, "hypervolume"].to_numpy()
        stat, p = wilcoxon(x, y, alternative="two-sided")
        rows.append({
            "baseline": baseline,
            "algorithm": algo,
            "n": int(common.size),
            "statistic": float(stat),
            "p_value": float(p),
            "median_diff": float(np.median(y - x)),
        })
    return pd.DataFrame(rows)


def write_report_md(
    out_path: Path,
    hv_df: pd.DataFrame,
    ref_point: tuple[float, float],
    stats_df: pd.DataFrame,
    tests_df: pd.DataFrame,
):
    def _md_table(df: pd.DataFrame) -> str:
        cols = list(df.columns)
        header = "| " + " | ".join(cols) + " |"
        sep = "| " + " | ".join(["---"] * len(cols)) + " |"
        rows = [
            "| " + " | ".join(str(v) for v in row) + " |"
            for row in df.itertuples(index=False)
        ]
        return "\n".join([header, sep] + rows)
    hv_summary = (
        hv_df.groupby("algorithm")["hypervolume"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )

    lines = []
    lines.append("# Equity Green-Stop Optimization Report")
    lines.append("")
    lines.append("## Hypervolume Summary")
    lines.append("")
    lines.append(_md_table(hv_summary))
    lines.append("")
    lines.append(f"Reference point: f1={ref_point[0]:.3f}, f2={ref_point[1]:.3f}")
    lines.append("")

    lines.append("## Wilcoxon Tests (Hypervolume)")
    lines.append("")
    if tests_df.empty:
        lines.append("No comparable seed sets for Wilcoxon tests.")
    else:
        lines.append(_md_table(tests_df))
    lines.append("")

    lines.append("## Non-dominated Front Stats")
    lines.append("")
    lines.append(_md_table(stats_df))
    lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def write_report_html(
    out_path: Path,
    hv_df: pd.DataFrame,
    tests_df: pd.DataFrame,
    stats_df: pd.DataFrame,
    pareto_img: str | None,
    equity_img: str | None,
    map_img: str | None,
):
    def _html_table(df: pd.DataFrame) -> str:
        return df.to_html(index=False, border=0)

    def _img_tag(path: str | None, title: str) -> str:
        if not path:
            return ""
        return f"<h3>{title}</h3><img src='{path}' style='max-width:100%;height:auto;'/>"

    hv_summary = (
        hv_df.groupby("algorithm")["hypervolume"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )

    html = f"""<!doctype html>
<html>
<head>
  <meta charset='utf-8'/>
  <title>Equity Green-Stop Report</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; }}
    table {{ border-collapse: collapse; margin-bottom: 24px; }}
    th, td {{ border: 1px solid #ddd; padding: 6px 10px; }}
    th {{ background: #f2f2f2; }}
    h2 {{ margin-top: 28px; }}
  </style>
  </head>
  <body>
    <h1>Equity Green-Stop Optimization Report</h1>
    <h2>Hypervolume Summary</h2>
    {_html_table(hv_summary)}
    <h2>Wilcoxon Tests (Hypervolume)</h2>
    {_html_table(tests_df) if not tests_df.empty else '<p>No comparable seed sets for tests.</p>'}
    <h2>Non-dominated Front Stats</h2>
    {_html_table(stats_df)}
    <h2>Figures</h2>
    {_img_tag(pareto_img, 'Pareto Fronts')}
    {_img_tag(equity_img, 'Equity Distribution (Knee Solution)')}
    {_img_tag(map_img, 'Selected Stops (Knee Solution)')}
  </body>
</html>"""
    out_path.write_text(html, encoding="utf-8")


def plot_pareto(run_dir: Path, algorithms: list[str], tag: str | None, out_path: Path) -> None:
    import matplotlib.pyplot as plt

    plt.figure(figsize=(7, 5))
    for algo in algorithms:
        by_seed = load_F(run_dir, algo, tag)
        if not by_seed:
            continue
        F = np.vstack(list(by_seed.values()))
        Fnd = nondominated(F)
        impact = -Fnd[:, 0]
        gini = Fnd[:, 1]
        plt.scatter(impact, gini, s=10, alpha=0.6, label=algo)

    plt.xlabel("Impact (higher is better)")
    plt.ylabel("Equity Gini (lower is better)")
    plt.title("Non-dominated Fronts")
    plt.legend(markerscale=2, fontsize=8)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=160)
    plt.close()


def plot_equity_distribution(
    features: pd.DataFrame,
    impact: np.ndarray,
    x: np.ndarray,
    out_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    district = features["district_id"].to_numpy().astype(int)
    district_pop = features.groupby("district_id")["pop_weight"].sum().to_numpy()
    benefit = np.bincount(district, weights=x * impact, minlength=district_pop.size)
    norm = np.where(district_pop > 0, benefit / district_pop, 0.0)

    plt.figure(figsize=(8, 4))
    plt.bar(range(len(norm)), norm)
    plt.xlabel("District (coded)")
    plt.ylabel("Normalized benefit")
    plt.title("Equity Distribution for Knee Solution")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=160)
    plt.close()


def plot_map(
    features: pd.DataFrame,
    x: np.ndarray,
    cfg: dict,
    out_path: Path,
) -> None:
    try:
        import geopandas as gpd
        from shapely.geometry import Point
    except Exception:
        return

    points = gpd.GeoDataFrame(
        features.copy(),
        geometry=[Point(xy) for xy in zip(features["x"], features["y"])],
        crs=cfg["crs_analysis"],
    )
    sel = points[x.astype(bool)]
    nonsel = points[~x.astype(bool)]

    districts_cfg = cfg.get("districts", {})
    path = districts_cfg.get("path")
    url = districts_cfg.get("url")
    if url and not path:
        cache = ROOT / "data" / "raw" / "districts.zip"
        path = str(cache) if cache.exists() else url

    try:
        districts = gpd.read_file(path) if path else None
        if districts is not None and districts.crs != points.crs:
            districts = districts.to_crs(points.crs)
    except Exception:
        districts = None

    if districts is not None:
        ax = districts.boundary.plot(figsize=(7, 6), color="#444", linewidth=0.5)
    else:
        import matplotlib.pyplot as plt

        ax = plt.figure(figsize=(7, 6)).gca()

    nonsel.plot(ax=ax, color="#9aa0a6", markersize=8, alpha=0.6)
    sel.plot(ax=ax, color="#d32f2f", markersize=18, alpha=0.9)

    try:
        import contextily as cx

        cx.add_basemap(ax, crs=points.crs, source=cx.providers.OpenStreetMap.Mapnik)
    except Exception:
        pass

    ax.set_axis_off()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    import matplotlib.pyplot as plt

    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def analyze(
    report_tag: str | None,
    algorithms: list[str],
    baseline: str,
    match_tag: str | None = None,
    config_path: str | None = None,
) -> dict:
    run_dir = ROOT / "data" / "results" / "runs"
    report_dir = ROOT / "data" / "results" / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    hv_df, ref = hypervolume_by_seed(run_dir, algorithms, match_tag)
    stats_df = front_stats(run_dir, algorithms, match_tag)
    tests_df = wilcoxon_tests(hv_df, baseline)

    tag = report_tag or "run"
    hv_df.to_csv(report_dir / f"hypervolume_{tag}.csv", index=False)
    stats_df.to_csv(report_dir / f"front_stats_{tag}.csv", index=False)
    tests_df.to_csv(report_dir / f"wilcoxon_{tag}.csv", index=False)

    report_path = report_dir / f"report_{tag}.md"
    pareto_path = report_dir / f"pareto_{tag}.png"
    plot_pareto(run_dir, algorithms, match_tag, pareto_path)
    equity_path = None
    map_path = None

    # Equity plot based on knee solution (if features available)
    if config_path:
        cfg = load_config(config_path)
        features_path = ROOT / "data" / "features" / f"stops_{tag}.csv"
        if features_path.exists():
            features = pd.read_csv(features_path)
            # compute impact
            lden = features["noise_lden"].to_numpy()
            lnight = features["noise_lnight"].to_numpy()
            pop_weight = features["pop_weight"].to_numpy()
            thr = float(cfg["objectives"]["lden_threshold"])
            lnight_w = float(cfg["objectives"]["lnight_weight"])
            impact = (np.maximum(0.0, lden - thr) + lnight_w * np.maximum(0.0, lnight - (thr - 5))) * pop_weight

            # pick knee solution from hv_fairswap if available, else baseline
            algo_pick = "hv_fairswap" if "hv_fairswap" in algorithms else baseline
            XF = load_XF(run_dir, algo_pick, match_tag)
            if XF:
                X = np.vstack([x for x, _ in XF])
                F = np.vstack([f for _, f in XF])
                nd_idx = nondominated_indices(F)
                Fnd = F[nd_idx]
                # knee on normalized objectives
                mins = Fnd.min(axis=0)
                maxs = Fnd.max(axis=0)
                Fn = (Fnd - mins) / (maxs - mins + 1e-9)
                knee = nd_idx[int(np.linalg.norm(Fn, axis=1).argmin())]
                x_knee = X[knee]
                equity_path = report_dir / f"equity_{tag}.png"
                plot_equity_distribution(features, impact, x_knee, equity_path)
                map_path = report_dir / f"map_{tag}.png"
                plot_map(features, x_knee, cfg, map_path)
    write_report_md(report_path, hv_df, ref, stats_df, tests_df)
    write_report_html(
        report_dir / f"report_{tag}.html",
        hv_df,
        tests_df,
        stats_df,
        pareto_img=pareto_path.name,
        equity_img=equity_path.name if equity_path else None,
        map_img=map_path.name if map_path else None,
    )

    return {
        "report": str(report_path),
        "reference_point": {"f1": ref[0], "f2": ref[1]},
        "hv_summary": hv_df.groupby("algorithm")["hypervolume"].mean().to_dict(),
    }


if __name__ == "__main__":
    import sys

    tag = sys.argv[1] if len(sys.argv) > 1 else None
    algos = ["nsga2", "hv_fairswap", "random", "greedy_noise", "greedy_equity"]
    baseline = "nsga2"
    summary = analyze(tag, algos, baseline, match_tag=tag, config_path=None)
    print(json.dumps(summary, indent=2))
