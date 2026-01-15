from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import re
import subprocess
from typing import Iterable

import requests
from PIL import Image


@dataclass
class LegendEntry:
    cls: int
    low: float
    high: float | None


def _download_legend(url: str, layer: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return dest
    params = {
        "SERVICE": "WMS",
        "REQUEST": "GetLegendGraphic",
        "VERSION": "1.3.0",
        "LAYER": layer,
        "FORMAT": "image/png",
    }
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    return dest


def _ocr_lines(img_path: Path) -> list[tuple[int, str]]:
    # Use tesseract TSV to keep line ordering
    cmd = [
        "tesseract",
        str(img_path),
        "stdout",
        "--psm",
        "6",
        "tsv",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    lines = proc.stdout.splitlines()
    if not lines:
        return []
    rows = []
    for line in lines[1:]:
        cols = line.split("\t")
        if len(cols) < 12:
            continue
        text = cols[11].strip()
        if not text:
            continue
        try:
            top = int(cols[7])
            left = int(cols[6])
            line_num = int(cols[4])
        except ValueError:
            continue
        rows.append((line_num, top, left, text))

    # Group by line_num and approximate top
    grouped: dict[tuple[int, int], list[tuple[int, str]]] = {}
    for line_num, top, left, text in rows:
        key = (line_num, top)
        grouped.setdefault(key, []).append((left, text))

    merged = []
    for (line_num, top), items in grouped.items():
        items.sort(key=lambda x: x[0])
        line_text = " ".join([t for _, t in items])
        merged.append((top, line_text))

    merged.sort(key=lambda x: x[0])
    return [(i, t) for i, t in merged]


def _parse_ranges(lines: Iterable[str]) -> list[tuple[float, float | None]]:
    ranges = []
    for line in lines:
        nums = re.findall(r"\d+(?:[\.,]\d+)?", line)
        if not nums:
            continue
        vals = [float(n.replace(",", ".")) for n in nums]
        if len(vals) >= 2:
            ranges.append((vals[0], vals[1]))
        else:
            ranges.append((vals[0], None))
    return ranges


def build_class_map(
    wms_url: str,
    layer: str,
    cache_dir: Path,
    order: str = "top_to_bottom",
    value_strategy: str = "lower",
    min_value: float | None = None,
    max_value: float | None = None,
    cache_suffix: str = "v2",
    snap_step: float | None = None,
    snap_tol: float = 2.0,
) -> dict[int, float]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_json = cache_dir / f"legend_{layer}_{cache_suffix}.json"
    if cache_json.exists():
        data = json.loads(cache_json.read_text(encoding="utf-8"))
        return {int(k): float(v) for k, v in data.items()}

    img_path = _download_legend(wms_url, layer, cache_dir / f"legend_{layer}.png")

    # Ensure image can be opened (forces download validation)
    Image.open(img_path).load()

    lines = _ocr_lines(img_path)
    ranges = _parse_ranges([t for _, t in lines])

    if not ranges:
        raise RuntimeError(f"No numeric ranges detected in legend for {layer}")

    if order == "bottom_to_top":
        ranges = list(reversed(ranges))

    filtered: list[tuple[float, float | None]] = []
    for low, high in ranges:
        if min_value is not None and low < min_value:
            continue
        if max_value is not None and low > max_value:
            continue
        if snap_step:
            snapped = round(low / snap_step) * snap_step
            if abs(snapped - low) <= snap_tol:
                low = snapped
        filtered.append((low, high))

    # Remove duplicates while preserving order
    deduped: list[tuple[float, float | None]] = []
    seen = set()
    for low, high in filtered:
        if low in seen:
            continue
        seen.add(low)
        deduped.append((low, high))

    class_map: dict[int, float] = {}
    for i, (low, high) in enumerate(deduped, start=1):
        if value_strategy == "mid" and high is not None:
            val = (low + high) / 2.0
        else:
            val = low
        class_map[i] = float(val)

    cache_json.write_text(json.dumps(class_map, indent=2), encoding="utf-8")
    return class_map


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--layer", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--order", default="top_to_bottom")
    parser.add_argument("--strategy", default="lower")
    parser.add_argument("--min", dest="min_value", type=float, default=None)
    parser.add_argument("--max", dest="max_value", type=float, default=None)
    args = parser.parse_args()

    out_path = Path(args.out)
    class_map = build_class_map(
        wms_url=args.url,
        layer=args.layer,
        cache_dir=out_path.parent,
        order=args.order,
        value_strategy=args.strategy,
        min_value=args.min_value,
        max_value=args.max_value,
    )
    out_path.write_text(json.dumps(class_map, indent=2), encoding="utf-8")
    print(json.dumps(class_map, indent=2))
