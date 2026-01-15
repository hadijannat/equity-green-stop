from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import re
from typing import Iterable
import requests


@dataclass
class WMSConfig:
    url: str
    layer: str
    crs: str
    version: str = "1.3.0"
    info_format: str = "text/plain"
    buffer_m: float = 25.0
    width: int = 101
    height: int = 101
    value_index: int = -1


def _parse_float(text: str, index: int) -> float | None:
    nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", text)
    if not nums:
        return None
    try:
        return float(nums[index])
    except Exception:
        return None


def _getfeatureinfo(session: requests.Session, cfg: WMSConfig, x: float, y: float) -> float | None:
    half = cfg.buffer_m
    bbox = (x - half, y - half, x + half, y + half)
    params = {
        "SERVICE": "WMS",
        "REQUEST": "GetFeatureInfo",
        "VERSION": cfg.version,
        "LAYERS": cfg.layer,
        "QUERY_LAYERS": cfg.layer,
        "CRS": cfg.crs,
        "SRS": cfg.crs,
        "BBOX": ",".join(str(v) for v in bbox),
        "WIDTH": str(cfg.width),
        "HEIGHT": str(cfg.height),
        "I": str(cfg.width // 2),
        "J": str(cfg.height // 2),
        "INFO_FORMAT": cfg.info_format,
    }
    resp = session.get(cfg.url, params=params, timeout=30)
    resp.raise_for_status()
    text = resp.text.strip()
    if "ServiceException" in text or "<ServiceException" in text:
        raise RuntimeError(text)
    return _parse_float(text, cfg.value_index)


def sample_wms_points(
    points: Iterable[tuple[float, float]],
    cfg: WMSConfig,
    max_workers: int = 6,
    log_every: int = 0,
) -> list[float]:
    pts = list(points)
    values = [float("nan")] * len(pts)

    with requests.Session() as session:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = {
                ex.submit(_getfeatureinfo, session, cfg, x, y): i
                for i, (x, y) in enumerate(pts)
            }
            for idx, fut in enumerate(as_completed(futures)):
                i = futures[fut]
                try:
                    val = fut.result()
                    values[i] = float("nan") if val is None else float(val)
                except Exception:
                    values[i] = float("nan")
                if log_every and (idx + 1) % log_every == 0:
                    print(f"[wms] {cfg.layer}: {idx + 1}/{len(pts)}")

    return values
