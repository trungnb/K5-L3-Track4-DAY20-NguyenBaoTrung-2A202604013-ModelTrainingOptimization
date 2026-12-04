"""Export a trained classification checkpoint to ONNX and benchmark val metrics + CPU latency.

    python scripts/benchmark_onnx.py runs/aug_s0 --data data/denpar_cls
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import env_info, file_digest, read_json, write_json  # noqa: E402
from eval_cls import collect_split_items, compute_cls_metrics, predict_probs  # noqa: E402


def measure_latency_ms(model, paths: list[str], imgsz: int, warmup: int) -> dict:
    for p in paths[: min(warmup, len(paths))]:
        model.predict(p, imgsz=imgsz, device="cpu", verbose=False)
    times_ms: list[float] = []
    for p in paths:
        t0 = time.perf_counter()
        model.predict(p, imgsz=imgsz, device="cpu", verbose=False)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=float)
    return {
        "n_images": len(times_ms),
        "mean_ms": round(float(arr.mean()), 3),
        "median_ms": round(float(statistics.median(times_ms)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="runs/<name> containing weights/best.pt")
    ap.add_argument("--data", required=True, help="Classification dataset root containing val/")
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--n-bench", type=int, default=100, help="number of val images for single-image CPU latency")
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    run = Path(args.run)
    best_pt = run / "weights" / "best.pt"
    if not best_pt.is_file():
        raise SystemExit(f"Không tìm thấy checkpoint: {best_pt}")
    val_dir = Path(args.data).resolve() / "val"
    if not val_dir.is_dir():
        raise SystemExit(f"Không tìm thấy thư mục val: {val_dir}")

    from ultralytics import YOLO

    pt_model = YOLO(str(best_pt), task="classify")
    ckpt = getattr(pt_model, "ckpt", None) or {}
    if not isinstance(ckpt, dict):
        ckpt = {}
    imgsz = args.imgsz or int((ckpt.get("train_args") or {}).get("imgsz", 256))

    exported = Path(pt_model.export(format="onnx", imgsz=imgsz))
    if not exported.is_file():
        raise SystemExit(f"Export ONNX thất bại: không thấy {exported}")

    onnx_model = YOLO(str(exported), task="classify")
    items, class_names = collect_split_items(val_dir)
    y_true = np.array([lbl for _, lbl in items], dtype=int)

    probs = predict_probs(onnx_model, items, class_names, imgsz=imgsz, device="cpu", batch=args.batch)
    severe_idx = class_names.index("2_severe") if "2_severe" in class_names else len(class_names) - 1
    metrics = compute_cls_metrics(y_true, probs, class_names, severe_idx=severe_idx)

    bench_paths = [str(p) for p, _ in items[: max(1, min(args.n_bench, len(items)))]]
    pt_lat = measure_latency_ms(pt_model, bench_paths, imgsz=imgsz, warmup=args.warmup)
    onnx_lat = measure_latency_ms(onnx_model, bench_paths, imgsz=imgsz, warmup=args.warmup)

    eval_val_path = run / "eval_val.json"
    delta_vs_pt = None
    if eval_val_path.is_file():
        base_val = read_json(eval_val_path)
        delta_vs_pt = {
            "macro_f1": round(metrics["macro_f1"] - float(base_val["macro_f1"]), 5),
            "recall_severe": round(metrics["recall_severe"] - float(base_val["recall_severe"]), 5),
            "acc": round(metrics["acc"] - float(base_val["acc"]), 5),
        }

    out = {
        "run": run.name,
        "split": "val",
        "format": "onnx",
        "imgsz": imgsz,
        "pt_weights": str(best_pt),
        "onnx_weights": str(exported),
        "pt_size_mb": round(best_pt.stat().st_size / (1024 * 1024), 3),
        "onnx_size_mb": round(exported.stat().st_size / (1024 * 1024), 3),
        "onnx_sha256": file_digest(exported),
        "env": env_info(),
        "latency_cpu_pt": pt_lat,
        "latency_cpu_onnx": onnx_lat,
        "speedup_mean": round(pt_lat["mean_ms"] / max(onnx_lat["mean_ms"], 1e-6), 3),
        "delta_vs_pt_val": delta_vs_pt,
    }
    out.update(metrics)
    write_json(out, run / "eval_val_onnx.json")
    print(
        f"ONNX val: macro_f1 {out['macro_f1']:.4f}  recall_severe {out['recall_severe']:.4f}  "
        f"CPU mean {onnx_lat['mean_ms']:.2f} ms/img vs PT {pt_lat['mean_ms']:.2f} ms/img "
        f"({out['speedup_mean']:.2f}x)"
    )


if __name__ == "__main__":
    main()
