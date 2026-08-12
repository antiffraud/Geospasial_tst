#!/usr/bin/env python3
"""
preview_shp.py — Render shapefile titik hasil deteksi di atas citra GeoTIFF
menjadi gambar JPG untuk pengecekan visual.

Berguna untuk melihat hasil script.py (yang tidak punya fitur preview) maupun
membandingkan dua shapefile sekaligus.

Contoh:
    python preview_shp.py output/sawit.shp
    python preview_shp.py output_frOG/sawit.shp --out output_frOG/preview_OG.jpg
    python preview_shp.py output/sawit.shp --compare output_frOG/sawit.shp
        -> output/sawit_vs_output_frOG_sawit_compare.jpg
    python preview_shp.py output/sawit.shp --tif input/sawit.tif --size 4000 --radius 6
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    import numpy as np
    import cv2
    import rasterio
    import geopandas as gpd
except ImportError as exc:  # pragma: no cover
    sys.exit(
        f"\n[!] Dependensi belum lengkap: {exc.name}\n"
        f"    source venv/bin/activate && pip install -r requirements.txt\n"
    )

SCRIPT_DIR = Path(__file__).resolve().parent


def find_tif(explicit: Path | None) -> Path:
    if explicit:
        return explicit
    folder = SCRIPT_DIR / "input"
    hits = sorted(p for p in folder.glob("*.tif")) + sorted(p for p in folder.glob("*.tiff"))
    if not hits:
        sys.exit(f"[!] Tidak ada .tif di {folder}. Pakai --tif untuk menunjuk file secara manual.")
    return hits[0]


def label_of(shp: Path) -> str:
    """Sertakan nama folder agar dua shapefile bernama sama tetap bisa dibedakan."""
    return f"{shp.parent.name}/{shp.name}" if shp.parent.name else shp.name


def render(tif: Path, layers: list[tuple[gpd.GeoDataFrame, tuple[int, int, int], str]],
           out_path: Path, max_side: int, radius: int):
    with rasterio.open(tif) as src:
        scale = min(1.0, max_side / max(src.width, src.height))
        ow, oh = max(1, int(src.width * scale)), max(1, int(src.height * scale))
        idx = [1, 2, 3] if src.count >= 3 else [1, 1, 1]
        arr = src.read(indexes=idx, out_shape=(3, oh, ow))
        img = np.transpose(arr, (1, 2, 0))
        if img.dtype != np.uint8:
            img = np.clip(img.astype(np.float32) / max(img.max(), 1) * 255, 0, 255).astype(np.uint8)
        img = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2BGR)
        inv = ~src.transform

        for i, (gdf, color, label) in enumerate(layers):
            if gdf.crs and src.crs and gdf.crs != src.crs:
                gdf = gdf.to_crs(src.crs)
            r = radius + i * 4              # layer kedua digambar lebih besar agar keduanya terlihat
            fill = -1 if i == 0 else 2      # layer pertama titik penuh, berikutnya lingkaran kosong
            for geom in gdf.geometry:
                px, py = inv * (geom.x, geom.y)
                cv2.circle(img, (int(px * scale), int(py * scale)), r, color, fill, cv2.LINE_AA)

        y = 8
        for (gdf, color, label) in layers:
            y += 34
            txt = f"{label}: {len(gdf)} titik"
            cv2.putText(img, txt, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(img, txt, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2, cv2.LINE_AA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"  Preview disimpan : {out_path}   ({ow}x{oh} px)")


def main():
    p = argparse.ArgumentParser(description="Render shapefile titik di atas GeoTIFF jadi gambar JPG.")
    p.add_argument("shp", type=Path, help="Shapefile titik hasil deteksi")
    p.add_argument("--compare", type=Path, default=None, help="Shapefile kedua untuk dibandingkan")
    p.add_argument("--tif", type=Path, default=None, help="Citra sumber (default: .tif pertama di input/)")
    p.add_argument("--out", type=Path, default=None, help="Path JPG keluaran")
    p.add_argument("--size", type=int, default=2500, help="Sisi terpanjang gambar keluaran (px)")
    p.add_argument("--radius", type=int, default=4, help="Radius penanda titik (px)")
    args = p.parse_args()

    tif = find_tif(args.tif)
    gdf = gpd.read_file(args.shp)
    layers = [(gdf, (0, 0, 255), f"MERAH = {label_of(args.shp)}")]
    if args.compare:
        layers.append((gpd.read_file(args.compare), (255, 150, 0), f"BIRU  = {label_of(args.compare)}"))

    if args.out:
        out = args.out
    elif args.compare:
        # nama khusus agar preview compare tidak menimpa preview single-layer
        out = args.shp.with_name(f"{args.shp.stem}_vs_{args.compare.parent.name}_{args.compare.stem}_compare.jpg")
    else:
        out = args.shp.with_name(args.shp.stem + "_preview.jpg")

    print(f"  Citra   : {tif}")
    render(tif, layers, out, args.size, args.radius)


if __name__ == "__main__":
    main()
