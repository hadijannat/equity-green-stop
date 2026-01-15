from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
import requests

from equity_green_stop.pipeline.wms import WMSConfig, sample_wms_points
from equity_green_stop.pipeline.legend import build_class_map

ROOT = Path(__file__).resolve().parents[3]


@dataclass
class RealDataArtifacts:
    features: pd.DataFrame
    district_pop: np.ndarray


def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return dest
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    return dest


def load_gtfs_stops(cfg: dict, raw_dir: Path) -> pd.DataFrame:
    gtfs = cfg.get("gtfs", {})
    url = gtfs.get("stops_zip_url") or gtfs.get("full_gtfs_url")
    if not url:
        raise ValueError("gtfs.stops_zip_url or gtfs.full_gtfs_url is required for real data")

    import hashlib
    key = hashlib.md5(url.encode("utf-8")).hexdigest()[:8]
    zip_path = _download(url, raw_dir / f"gtfs_{key}.zip")

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        if "stops.txt" in names:
            with zf.open("stops.txt") as f:
                df = pd.read_csv(f)
        else:
            # Try any file containing 'stops' with a CSV/TSV delimiter
            stop_files = [n for n in names if "stops" in n.lower() and n.lower().endswith((".csv", ".txt"))]
            if not stop_files:
                raise ValueError("GTFS zip has no stops.txt or stops CSV file")
            # Try common encodings and delimiters
            df = None
            for name in stop_files:
                with zf.open(name) as f:
                    for enc in ("utf-8", "latin-1", "cp1252"):
                        try:
                            df_try = pd.read_csv(f, encoding=enc, sep=None, engine="python")
                            df = df_try
                            break
                        except Exception:
                            f.seek(0)
                    if df is not None:
                        break
            if df is None:
                raise ValueError("Failed to parse stops file from GTFS zip")

    required = {"stop_id", "stop_lat", "stop_lon"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing GTFS columns: {sorted(missing)}")

    try:
        from pyproj import Transformer
    except Exception as exc:  # pragma: no cover
        raise ImportError("pyproj is required for CRS transforms") from exc

    transformer = Transformer.from_crs("EPSG:4326", cfg["crs_analysis"], always_xy=True)
    x, y = transformer.transform(df["stop_lon"].to_numpy(), df["stop_lat"].to_numpy())
    df = df[["stop_id"]].copy()
    df["x"] = x
    df["y"] = y
    return df


def load_districts(cfg: dict, raw_dir: Path):
    districts_cfg = cfg.get("districts", {})
    url = districts_cfg.get("url")
    path = districts_cfg.get("path")
    if not url and not path:
        raise ValueError("districts.url or districts.path is required")

    if url:
        dst = _download(url, raw_dir / "districts.zip")
        path = str(dst)

    try:
        import geopandas as gpd
    except Exception as exc:  # pragma: no cover
        raise ImportError("geopandas is required for district polygons") from exc

    gdf = gpd.read_file(path)
    return gdf


def assign_districts(stops: pd.DataFrame, districts_gdf, district_id_col: str | None):
    try:
        import geopandas as gpd
        from shapely.geometry import Point
    except Exception as exc:  # pragma: no cover
        raise ImportError("geopandas/shapely required for spatial join") from exc

    stops_gdf = gpd.GeoDataFrame(
        stops.copy(),
        geometry=[Point(xy) for xy in zip(stops["x"], stops["y"])],
        crs=districts_gdf.crs,
    )

    joined = gpd.sjoin(stops_gdf, districts_gdf, how="left", predicate="within")

    if district_id_col and district_id_col in joined.columns:
        categories = districts_gdf[district_id_col].dropna().unique()
        joined["district_id"] = pd.Categorical(
            joined[district_id_col],
            categories=categories,
        ).codes
    else:
        # If no id column, build from index
        joined["district_id"] = joined["index_right"].fillna(-1).astype(int)
        # normalize to 0..n-1 for valid joins
        valid = joined["district_id"] >= 0
        codes = joined.loc[valid, "district_id"].astype("category").cat.codes
        joined.loc[valid, "district_id"] = codes

    joined = joined.drop(columns=["geometry"], errors="ignore")
    return pd.DataFrame(joined)


def _sample_raster(points: np.ndarray, raster_path: str, target_crs: str) -> np.ndarray:
    try:
        import rasterio
    except Exception as exc:  # pragma: no cover
        raise ImportError("rasterio is required for raster sampling") from exc

    with rasterio.open(raster_path) as src:
        if src.crs and str(src.crs) != target_crs:
            try:
                from pyproj import Transformer
            except Exception as exc:  # pragma: no cover
                raise ImportError("pyproj is required for CRS transforms") from exc
            transformer = Transformer.from_crs(target_crs, src.crs, always_xy=True)
            xs, ys = transformer.transform(points[:, 0], points[:, 1])
            pts = list(zip(xs, ys))
        else:
            pts = list(map(tuple, points))
        samples = np.array([v[0] for v in src.sample(pts)], dtype=float)
    return samples


def load_noise(cfg: dict, stops: pd.DataFrame, districts_gdf=None) -> tuple[np.ndarray, np.ndarray]:
    noise_cfg = cfg.get("noise", {})
    lden_path = noise_cfg.get("lden_raster_path")
    lnight_path = noise_cfg.get("lnight_raster_path")
    lden_url = noise_cfg.get("lden_raster_url")
    lnight_url = noise_cfg.get("lnight_raster_url")
    wms_url = noise_cfg.get("wms_url")

    raw_dir = ROOT / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    if lden_url and not lden_path:
        lden_path = str(_download(lden_url, raw_dir / "noise_lden.tif"))
    if lnight_url and not lnight_path:
        lnight_path = str(_download(lnight_url, raw_dir / "noise_lnight.tif"))

    if lden_path and lnight_path:
        pts = stops[["x", "y"]].to_numpy()
        lden = _sample_raster(pts, lden_path, cfg["crs_analysis"])
        lnight = _sample_raster(pts, lnight_path, cfg["crs_analysis"])
        return lden, lnight

    # WMS GetFeatureInfo fallback
    if not wms_url:
        raise ValueError(
            "Provide noise.lden_raster_path and noise.lnight_raster_path (or URLs), "
            "or noise.wms_url with layers."
        )

    lden_layers = noise_cfg.get("lden_layers") or [noise_cfg.get("lden_layer")]
    lnight_layers = noise_cfg.get("lnight_layers") or [noise_cfg.get("lnight_layer")]
    lden_layers = [l for l in lden_layers if l]
    lnight_layers = [l for l in lnight_layers if l]
    if not lden_layers or not lnight_layers:
        raise ValueError("Provide noise.lden_layer(s) and noise.lnight_layer(s) for WMS sampling.")

    combine = noise_cfg.get("combine", "max")
    buffer_m = float(noise_cfg.get("wms_buffer_m", 25.0))
    width = int(noise_cfg.get("wms_width", 101))
    height = int(noise_cfg.get("wms_height", 101))
    info_format = noise_cfg.get("wms_info_format", "text/plain")
    version = noise_cfg.get("wms_version", "1.3.0")
    max_workers = int(noise_cfg.get("wms_max_workers", 6))
    log_every = int(noise_cfg.get("wms_log_every", 0))
    value_index = int(noise_cfg.get("wms_value_index", -1))
    class_step = float(noise_cfg.get("wms_class_step", 5.0))
    base_lden = float(noise_cfg.get("wms_class_base_lden", 55.0))
    base_lnight = float(noise_cfg.get("wms_class_base_lnight", 50.0))
    class_floor = float(noise_cfg.get("wms_class_floor", 0.0))
    use_legend = bool(noise_cfg.get("wms_use_legend", False))
    legend_order = noise_cfg.get("wms_legend_order", "top_to_bottom")
    legend_value = noise_cfg.get("wms_legend_value", "lower")
    class_map_path = noise_cfg.get("wms_class_map_path")

    pts = list(map(tuple, stops[["x", "y"]].to_numpy()))

    def _sample_layers(layers: list[str], base: float) -> np.ndarray:
        arrays = []
        for layer in layers:
            cfg_wms = WMSConfig(
                url=wms_url,
                layer=layer,
                crs=cfg["crs_analysis"],
                version=version,
                info_format=info_format,
                buffer_m=buffer_m,
                width=width,
                height=height,
                value_index=value_index,
            )
            vals = sample_wms_points(pts, cfg_wms, max_workers=max_workers, log_every=log_every)
            arrays.append(np.array(vals, dtype=float))
        if combine == "sum":
            merged = np.nansum(arrays, axis=0)
        else:
            merged = np.nanmax(arrays, axis=0)
        if class_map_path:
            import json as _json
            path = Path(class_map_path)
            class_map = _json.loads(path.read_text(encoding="utf-8"))
            mapped = np.array(
                [
                    class_map.get(str(int(v)), class_map.get(int(v), class_floor))
                    if not np.isnan(v)
                    else class_floor
                    for v in merged
                ],
                dtype=float,
            )
            return mapped
        if use_legend:
            class_map = build_class_map(
                wms_url=wms_url,
                layer=layers[0],
                cache_dir=ROOT / "data" / "raw",
                order=legend_order,
                value_strategy=legend_value,
                min_value=base - 5,
                max_value=base + 40,
                snap_step=class_step,
                snap_tol=2.5,
            )
            vals = [class_map.get(k) for k in sorted(class_map.keys())]
            valid = (
                len(vals) >= 3
                and all(v is not None for v in vals)
                and all(vals[i] <= vals[i + 1] for i in range(len(vals) - 1))
            )
            if valid:
                mapped = np.array(
                    [
                        class_map.get(int(v), class_floor) if not np.isnan(v) else class_floor
                        for v in merged
                    ],
                    dtype=float,
                )
                return mapped
            print(f"[wms] legend OCR unreliable for {layers[0]}, falling back to base/step mapping")
        # Map class values to approximate dB levels
        mapped = np.where(
            np.isnan(merged) | (merged <= 0),
            class_floor,
            base + (merged - 1.0) * class_step,
        )
        return mapped

    lden = _sample_layers(lden_layers, base_lden)
    lnight = _sample_layers(lnight_layers, base_lnight)
    return lden, lnight


def build_real_features(cfg: dict) -> RealDataArtifacts:
    raw_dir = ROOT / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    stops = load_gtfs_stops(cfg, raw_dir)
    districts = load_districts(cfg, raw_dir)
    district_id_col = cfg.get("districts", {}).get("id_col")
    district_pop_col = cfg.get("districts", {}).get("pop_col")

    stops = assign_districts(stops, districts, district_id_col)
    # Drop stops that did not join to a district
    stops = stops[stops["district_id"] >= 0].reset_index(drop=True)

    # Noise
    lden, lnight = load_noise(cfg, stops, districts)
    stops["noise_lden"] = lden
    stops["noise_lnight"] = lnight

    # District population
    if (
        district_id_col
        and district_pop_col
        and district_id_col in districts.columns
        and district_pop_col in districts.columns
    ):
        categories = districts[district_id_col].dropna().unique()
        id_to_code = {val: i for i, val in enumerate(categories)}
        district_pop = np.zeros(len(categories), dtype=float)
        for _, row in districts[[district_id_col, district_pop_col]].iterrows():
            code = id_to_code.get(row[district_id_col])
            if code is not None:
                district_pop[code] = float(row[district_pop_col])
    elif cfg.get("districts", {}).get("population_csv"):
        pop_cfg = cfg["districts"]
        pop_csv = Path(pop_cfg["population_csv"])
        pop_id_col = pop_cfg.get("population_id_col", district_id_col)
        pop_val_col = pop_cfg.get("population_value_col")
        if pop_id_col is None or pop_val_col is None:
            raise ValueError("population_id_col and population_value_col are required for population_csv")
        pop_df = pd.read_csv(pop_csv)
        categories = districts[district_id_col].dropna().unique() if district_id_col else pop_df[pop_id_col].dropna().unique()
        id_to_code = {val: i for i, val in enumerate(categories)}
        district_pop = np.zeros(len(categories), dtype=float)
        for _, row in pop_df[[pop_id_col, pop_val_col]].iterrows():
            code = id_to_code.get(row[pop_id_col])
            if code is not None:
                district_pop[code] = float(row[pop_val_col])
    else:
        # Fallback: equal population by district count
        n_d = int(stops["district_id"].max() + 1)
        district_pop = np.ones(n_d, dtype=float)

    # Pop weight: distribute district population across stops
    counts = stops.groupby("district_id")["stop_id"].transform("count").to_numpy()
    counts = np.where(counts > 0, counts, 1)
    stops["pop_weight"] = district_pop[stops["district_id"].to_numpy()] / counts

    # Cost model
    cost_base = float(cfg.get("cost", {}).get("base", 10000.0))
    cost_spread = float(cfg.get("cost", {}).get("spread", 5000.0))
    seed = int(cfg.get("cost", {}).get("seed", 42))
    rng = np.random.default_rng(seed)
    stops["cost"] = cost_base + rng.uniform(0, 1, size=stops.shape[0]) * cost_spread

    features = stops[[
        "stop_id",
        "x",
        "y",
        "district_id",
        "noise_lden",
        "noise_lnight",
        "pop_weight",
        "cost",
    ]].copy()

    return RealDataArtifacts(features=features, district_pop=district_pop)
