from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------- dependencies
try:
    import numpy as np
    import cv2
    import rasterio
    from rasterio.windows import Window
    import geopandas as gpd
    from shapely.geometry import Point
    from tqdm import tqdm
except ImportError as exc:  # pragma: no cover
    sys.exit(
        f"\n[!] Dependensi belum lengkap: {exc.name}\n"
        f"    Aktifkan venv lalu jalankan:\n"
        f"        source venv/bin/activate\n"
        f"        pip install -r requirements.txt\n"
    )

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = SCRIPT_DIR / "input"
DEFAULT_OUTPUT = SCRIPT_DIR / "output"
DEFAULT_NAMES = ["sawit"]


def find_default_model() -> Path:
    """Cari model ONNX: folder model/ lebih dulu, lalu folder script."""
    for cand in (SCRIPT_DIR / "model", SCRIPT_DIR):
        if cand.is_dir():
            hits = sorted(cand.glob("*.onnx"))
            if hits:
                return hits[0]
    return SCRIPT_DIR / "model" / "palmCounting-model.onnx"


# ==================================================================== model I/O
def load_labels(data_yaml: Path | None) -> list[str]:
    """Ambil nama kelas dari data.yaml bila diberikan, jika tidak pakai default."""
    if data_yaml is None:
        return DEFAULT_NAMES
    import yaml  # hanya dibutuhkan jika --data-yaml dipakai

    with open(data_yaml, "r") as f:
        data = yaml.safe_load(f)
    names = data["names"]
    if isinstance(names, dict):  # format {0: 'sawit'}
        names = [names[k] for k in sorted(names)]
    return list(names)


def load_model(model_path: Path, use_gpu: bool = False):
    net = cv2.dnn.readNetFromONNX(str(model_path))
    if use_gpu:
        # Hanya berlaku bila OpenCV di-build dengan CUDA (tidak berlaku di macOS).
        try:
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
            net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
        except cv2.error as e:
            print(f"  [!] Backend CUDA tidak tersedia, kembali ke CPU ({e.err.strip()})")
    # Untuk CPU: biarkan backend default OpenCV. Memaksa DNN_TARGET_CPU pada
    # OpenCV versi baru hanya memunculkan peringatan "Targets are not supported
    # by the new graph engine" tanpa manfaat apa pun.
    return net


def detect_tile(tile_rgb, net, labels, imgsz, conf_thres, nms_thres):
    """Inferensi YOLOv5 pada satu ubin RGB (HxWx3, uint8).

    Output ONNX: (1, 25200, 6) = [cx, cy, w, h, objectness, class_scores...]
    Mengembalikan list dict dengan koordinat piksel relatif terhadap ubin.
    """
    h, w = tile_rgb.shape[:2]
    side = max(h, w)
    canvas = np.zeros((side, side, 3), dtype=np.uint8)
    canvas[:h, :w] = tile_rgb

    # tile sudah RGB (dibaca via rasterio), jadi swapRB=False
    blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, (imgsz, imgsz), swapRB=False, crop=False)
    net.setInput(blob)
    preds = net.forward()[0]  # (25200, 5+nc)

    scale = side / imgsz
    obj = preds[:, 4]
    mask = obj > conf_thres
    if not mask.any():
        return []

    rows = preds[mask]
    cls_scores = rows[:, 5:]
    cls_ids = cls_scores.argmax(axis=1)
    cls_conf = cls_scores.max(axis=1)
    scores = obj[mask] * cls_conf

    keep = scores > conf_thres
    if not keep.any():
        return []
    rows, cls_ids, scores = rows[keep], cls_ids[keep], scores[keep]

    cx, cy, bw, bh = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]
    left = ((cx - 0.5 * bw) * scale).astype(int)
    top = ((cy - 0.5 * bh) * scale).astype(int)
    bw_s = (bw * scale).astype(int)
    bh_s = (bh * scale).astype(int)

    boxes = np.stack([left, top, bw_s, bh_s], axis=1).tolist()
    scores_l = scores.astype(float).tolist()

    idxs = cv2.dnn.NMSBoxes(boxes, scores_l, conf_thres, nms_thres)
    if len(idxs) == 0:
        return []
    idxs = np.array(idxs).flatten()

    out = []
    for i in idxs:
        x, y, bwi, bhi = boxes[i]
        out.append(
            {
                "cx_px": x + bwi / 2.0,
                "cy_px": y + bhi / 2.0,
                "w_px": bwi,
                "h_px": bhi,
                "confidence": scores_l[i],
                "class_name": labels[int(cls_ids[i])] if int(cls_ids[i]) < len(labels) else "obj",
            }
        )
    return out


# ======================================================================= tiling
def plan_windows(width: int, height: int, tile_w: int, tile_h: int):
    """Susun daftar (col_off, row_off) dengan overlap merata, sama seperti script asli."""
    import math

    tile_w = min(tile_w, width)
    tile_h = min(tile_h, height)
    n_x = math.ceil(width / tile_w)
    n_y = math.ceil(height / tile_h)

    def offsets(n, total, size):
        if n <= 1:
            return [0]
        step = (total - size) / (n - 1)
        return [int(round(i * step)) for i in range(n)]

    xs = offsets(n_x, width, tile_w)
    ys = offsets(n_y, height, tile_h)
    return [(x, y, tile_w, tile_h) for x in xs for y in ys]


def read_tile_rgb(src, col_off, row_off, tile_w, tile_h):
    """Baca ubin sebagai array RGB uint8 (HxWx3)."""
    win = Window(col_off, row_off, tile_w, tile_h)
    if src.count >= 3:
        idx = [1, 2, 3]
    else:
        idx = [1, 1, 1]
    arr = src.read(indexes=idx, window=win, boundless=True, fill_value=0)
    if arr.dtype != np.uint8:  # normalisasi citra 16-bit / float ke 8-bit
        a = arr.astype(np.float32)
        lo, hi = np.percentile(a, [1, 99]) if a.size else (0, 1)
        hi = hi if hi > lo else lo + 1
        arr = np.clip((a - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
    return np.transpose(arr, (1, 2, 0))


# ======================================================================= dedup
def dedupe(xs, ys, confs, min_dist):
    """Buang deteksi ganda di area overlap: greedy (confidence tertinggi menang),
    memakai grid hashing sehingga tetap cepat untuk ratusan ribu titik."""
    if min_dist <= 0 or len(xs) == 0:
        return np.arange(len(xs))

    order = np.argsort(-confs)
    cell = float(min_dist)
    grid: dict[tuple[int, int], list[tuple[float, float]]] = {}
    keep: list[int] = []
    r2 = min_dist * min_dist

    for i in order:
        x, y = float(xs[i]), float(ys[i])
        gx, gy = int(x // cell), int(y // cell)
        dup = False
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for px, py in grid.get((gx + dx, gy + dy), ()):
                    if (px - x) ** 2 + (py - y) ** 2 < r2:
                        dup = True
                        break
                if dup:
                    break
            if dup:
                break
        if not dup:
            grid.setdefault((gx, gy), []).append((x, y))
            keep.append(int(i))

    return np.array(sorted(keep), dtype=int)


# ==================================================================== pipeline
def process_raster(tif_path: Path, net, labels, args) -> gpd.GeoDataFrame:
    with rasterio.open(tif_path) as src:
        crs = src.crs
        transform = src.transform
        windows = plan_windows(src.width, src.height, args.tile, args.tile)

        gsd_x, gsd_y = abs(transform.a), abs(transform.e)
        unit = "derajat" if (crs and crs.is_geographic) else "meter"
        print(f"\n  Ukuran   : {src.width} x {src.height} px, {src.count} band ({src.dtypes[0]})")
        print(f"  CRS      : {crs}")
        print(f"  GSD      : {gsd_x:.4f} x {gsd_y:.4f} {unit}/px")
        print(f"  Tile     : {args.tile}px -> {len(windows)} ubin\n")

        xs, ys, confs, names = [], [], [], []
        empty = 0

        for col_off, row_off, tw, th in tqdm(windows, desc="  Deteksi", unit="tile"):
            tile = read_tile_rgb(src, col_off, row_off, tw, th)
            if tile.max() == 0:  # ubin kosong / nodata
                empty += 1
                continue

            dets = detect_tile(tile, net, labels, args.imgsz, args.conf, args.nms)
            for d in dets:
                gx = col_off + d["cx_px"]
                gy = row_off + d["cy_px"]
                wx, wy = transform * (gx, gy)  # piksel -> koordinat peta
                xs.append(wx)
                ys.append(wy)
                confs.append(d["confidence"])
                names.append(d["class_name"])

    print(f"  Ubin kosong dilewati : {empty}")
    print(f"  Deteksi mentah       : {len(xs)}")

    if not xs:
        return gpd.GeoDataFrame({"class_name": [], "confidence": []}, geometry=[], crs=crs)

    xs_a, ys_a, confs_a = np.array(xs), np.array(ys), np.array(confs)
    keep = dedupe(xs_a, ys_a, confs_a, args.min_dist)
    print(f"  Setelah dedup ({args.min_dist} {unit}) : {len(keep)}")

    return gpd.GeoDataFrame(
        {
            "class_name": [names[i] for i in keep],
            "confidence": np.round(confs_a[keep], 4),
        },
        geometry=[Point(xs_a[i], ys_a[i]) for i in keep],
        crs=crs,
    )


def save_preview(tif_path: Path, gdf: gpd.GeoDataFrame, out_png: Path, max_side: int = 2000):
    """Simpan citra beranotasi (titik deteksi) untuk pengecekan visual cepat."""
    with rasterio.open(tif_path) as src:
        scale = min(1.0, max_side / max(src.width, src.height))
        ow, oh = max(1, int(src.width * scale)), max(1, int(src.height * scale))
        idx = [1, 2, 3] if src.count >= 3 else [1, 1, 1]
        arr = src.read(indexes=idx, out_shape=(3, oh, ow))
        img = np.transpose(arr, (1, 2, 0))
        if img.dtype != np.uint8:
            img = np.clip(img.astype(np.float32) / img.max() * 255, 0, 255).astype(np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        inv = ~src.transform
        for geom in gdf.geometry:
            px, py = inv * (geom.x, geom.y)
            cv2.circle(img, (int(px * scale), int(py * scale)), 4, (0, 0, 255), 1, cv2.LINE_AA)
        cv2.putText(img, f"{len(gdf)} sawit", (12, 34), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(out_png), img)


def save_csv(gdf: gpd.GeoDataFrame, out_csv: Path):
    wgs = gdf.to_crs(4326) if gdf.crs and not gdf.crs.is_geographic else gdf
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "class_name", "confidence", "x", "y", "lon", "lat"])
        for i, (row, ll) in enumerate(zip(gdf.itertuples(), wgs.geometry), start=1):
            w.writerow([i, row.class_name, row.confidence,
                        f"{row.geometry.x:.3f}", f"{row.geometry.y:.3f}",
                        f"{ll.x:.8f}", f"{ll.y:.8f}"])


# ========================================================================= main
def main():
    p = argparse.ArgumentParser(
        description="Deteksi & hitung pohon sawit dari GeoTIFF memakai model YOLOv5 ONNX.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("input", type=Path, nargs="?", default=DEFAULT_INPUT,
                   help="File .tif atau folder berisi file .tif (default: folder input/)")
    p.add_argument("--model", type=Path, default=find_default_model(), help="Path model ONNX")
    p.add_argument("--data-yaml", type=Path, default=None, help="data.yaml (opsional; default kelas: sawit)")
    p.add_argument("--out", type=Path, default=DEFAULT_OUTPUT, help="Folder output")
    p.add_argument("--tile", type=int, default=640, help="Ukuran ubin (px)")
    p.add_argument("--imgsz", type=int, default=640, help="Ukuran input model")
    p.add_argument("--conf", type=float, default=0.30, help="Confidence threshold (0-1)")
    p.add_argument("--nms", type=float, default=0.30, help="NMS IoU threshold (0-1)")
    p.add_argument("--min-dist", type=float, default=3.0,
                   help="Jarak minimum antar pohon untuk dedup, dalam satuan CRS (meter untuk UTM)")
    p.add_argument("--csv", action="store_true", help="Ikut simpan CSV koordinat")
    p.add_argument("--gpkg", action="store_true", help="Ikut simpan GeoPackage")
    p.add_argument("--preview", action="store_true", help="Ikut simpan gambar preview beranotasi")
    p.add_argument("--gpu", action="store_true", help="Coba backend CUDA (butuh OpenCV build CUDA)")
    args = p.parse_args()

    if not args.model.exists():
        sys.exit(f"[!] Model tidak ditemukan: {args.model}")
    if not args.input.exists():
        sys.exit(f"[!] Input tidak ditemukan: {args.input}")

    if args.input.is_dir():
        tifs = sorted([f for f in args.input.iterdir() if f.suffix.lower() in (".tif", ".tiff")])
    else:
        tifs = [args.input]
    if not tifs:
        sys.exit(f"[!] Tidak ada file .tif di {args.input}")

    args.out.mkdir(parents=True, exist_ok=True)
    labels = load_labels(args.data_yaml)

    print("=" * 62)
    print("  DETEKSI SAWIT — YOLOv5 ONNX")
    print("=" * 62)
    print(f"  Model  : {args.model.name}   kelas: {labels}")
    print(f"  Input  : {len(tifs)} file")
    print(f"  Param  : conf={args.conf}  nms={args.nms}  min_dist={args.min_dist}")

    net = load_model(args.model, use_gpu=args.gpu)
    grand_total = 0

    for tif in tifs:
        t0 = time.time()
        print("\n" + "-" * 62)
        print(f"  {tif.name}")
        print("-" * 62)

        gdf = process_raster(tif, net, labels, args)
        stem = tif.stem
        shp = args.out / f"{stem}.shp"

        if len(gdf) == 0:
            print("  [!] Tidak ada deteksi — shapefile tidak dibuat.")
            continue

        gdf.to_file(shp)
        print(f"\n  Shapefile : {shp}")
        if args.gpkg:
            gpkg = args.out / f"{stem}.gpkg"
            gdf.to_file(gpkg, driver="GPKG", layer="sawit")
            print(f"  GeoPackage: {gpkg}")
        if args.csv:
            out_csv = args.out / f"{stem}.csv"
            save_csv(gdf, out_csv)
            print(f"  CSV       : {out_csv}")
        if args.preview:
            png = args.out / f"{stem}_preview.jpg"
            save_preview(tif, gdf, png)
            print(f"  Preview   : {png}")

        grand_total += len(gdf)
        print(f"\n  >> {len(gdf)} pohon sawit terdeteksi  ({time.time() - t0:.1f} detik)")

    print("\n" + "=" * 62)
    print(f"  SELESAI — total {grand_total} pohon dari {len(tifs)} file")
    print("=" * 62)


if __name__ == "__main__":
    main()
