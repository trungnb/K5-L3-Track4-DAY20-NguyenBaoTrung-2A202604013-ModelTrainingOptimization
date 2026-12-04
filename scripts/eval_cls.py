"""Evaluate a classification run (e.g. yolo26n-cls) on DenPAR splits (`val` or `test`).

    python scripts/eval_cls.py runs/base_s0 --data data/denpar_cls --preview
    python scripts/eval_cls.py runs/aug_s0 --data data/denpar_cls --split test --final

Default split is `val`. Validation writes `curves` (binary `2_severe` vs rest PR/F1 vs
confidence threshold) so `tools/calibrate.py` can choose the operating threshold on `val`.
Test requires `--final`, reads `threshold.json` (or `--threshold`), logs to `runs/TEST_LOG.txt`,
and drops `curves` from `eval_test.json`.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from common import IMG_EXT, RUNS, default_device, env_info, file_digest, read_json, write_json  # noqa: E402

DEFAULT_CLASSES = ("0_low", "1_moderate", "2_severe")


def collect_split_items(split_dir: Path) -> tuple[list[tuple[Path, int]], list[str]]:
    if not split_dir.is_dir():
        raise SystemExit(f"Không tìm thấy thư mục split: {split_dir}")
    class_dirs = sorted(d.name for d in split_dir.iterdir() if d.is_dir() and not d.name.startswith("."))
    if not class_dirs:
        raise SystemExit(f"Không có thư mục lớp nào trong {split_dir}")
    if set(DEFAULT_CLASSES).issubset(set(class_dirs)):
        extra = [c for c in class_dirs if c not in DEFAULT_CLASSES]
        class_names = list(DEFAULT_CLASSES) + extra
    else:
        class_names = class_dirs
    items: list[tuple[Path, int]] = []
    for idx, cls_name in enumerate(class_names):
        cls_dir = split_dir / cls_name
        for p in sorted(cls_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in IMG_EXT:
                items.append((p, idx))
    if not items:
        raise SystemExit(f"Không có ảnh hợp lệ nào trong {split_dir}")
    return items, class_names


def dir_split_digest(split_dir: Path) -> str:
    items, class_names = collect_split_items(split_dir)
    digest = hashlib.sha256(",".join(class_names).encode("utf-8"))
    for path, _ in items:
        rel = path.relative_to(split_dir).as_posix()
        digest.update(os.fsencode(rel))
        digest.update(b"\0")
        digest.update(file_digest(path).encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest()


def compute_cls_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    class_names: list[str],
    threshold: float | None = None,
    severe_idx: int = 2,
) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs, dtype=float)
    n_cls = len(class_names)
    if probs.ndim != 2 or probs.shape != (len(y_true), n_cls):
        raise ValueError(f"probs shape {probs.shape} does not match ({len(y_true)}, {n_cls})")

    y_pred = probs.argmax(axis=1)
    cm = np.zeros((n_cls, n_cls), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    acc = float((y_pred == y_true).mean())
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0).astype(float) - tp
    fn = cm.sum(axis=1).astype(float) - tp

    prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1.0), 0.0)
    rec = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1.0), 0.0)
    f1 = np.where(prec + rec > 0, 2.0 * prec * rec / np.maximum(prec + rec, 1e-16), 0.0)
    macro_f1 = float(f1.mean())

    per_class = {
        name: {
            "precision": round(float(prec[i]), 5),
            "recall": round(float(rec[i]), 5),
            "f1": round(float(f1[i]), 5),
            "support": int(cm[i].sum()),
        }
        for i, name in enumerate(class_names)
    }

    # Quadratic Weighted Kappa on ordinal classes 0 < 1 < ... < n_cls - 1
    O = cm.astype(float)
    N = float(O.sum())
    if N > 0 and n_cls > 1:
        E = np.outer(O.sum(axis=1), O.sum(axis=0)) / N
        idx = np.arange(n_cls)
        W = ((idx[:, None] - idx[None, :]) ** 2) / float((n_cls - 1) ** 2)
        denom = float((W * E).sum())
        qwk = 1.0 - float((W * O).sum()) / denom if denom > 0 else 0.0
    else:
        qwk = 0.0

    # Binary 2_severe detection curves for calibrate.py
    sev_i = severe_idx if 0 <= severe_idx < n_cls else n_cls - 1
    y_bin = y_true == sev_i
    p_sev = probs[:, sev_i]
    confs = np.linspace(0.0, 1.0, 101)
    c_prec, c_rec, c_f1 = [], [], []
    for c in confs:
        pred_pos = p_sev >= c
        tp_c = int((pred_pos & y_bin).sum())
        fp_c = int((pred_pos & ~y_bin).sum())
        fn_c = int((~pred_pos & y_bin).sum())
        p_c = tp_c / (tp_c + fp_c) if (tp_c + fp_c) > 0 else 1.0
        r_c = tp_c / (tp_c + fn_c) if (tp_c + fn_c) > 0 else 0.0
        f1_c = (2.0 * p_c * r_c / (p_c + r_c)) if (p_c + r_c) > 0 else 0.0
        c_prec.append(round(float(p_c), 4))
        c_rec.append(round(float(r_c), 4))
        c_f1.append(round(float(f1_c), 4))

    mod_i = 1 if n_cls > 1 else 0
    out = {
        "macro_f1": round(macro_f1, 5),
        "recall_severe": round(float(rec[sev_i]), 5),
        "precision_severe": round(float(prec[sev_i]), 5),
        "f1_severe": round(float(f1[sev_i]), 5),
        "recall_moderate": round(float(rec[mod_i]), 5),
        "f1_moderate": round(float(f1[mod_i]), 5),
        "acc": round(acc, 5),
        "qwk": round(float(qwk), 5),
        "n_classes_seen": int((cm.sum(axis=1) > 0).sum()),
        "n_samples": int(len(y_true)),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "curves": {
            "conf": [round(float(x), 4) for x in confs],
            "precision": c_prec,
            "recall": c_rec,
            "f1": c_f1,
        },
    }

    if threshold is not None:
        pred_pos = p_sev >= threshold
        tp_t = int((pred_pos & y_bin).sum())
        fp_t = int((pred_pos & ~y_bin).sum())
        fn_t = int((~pred_pos & y_bin).sum())
        p_t = tp_t / (tp_t + fp_t) if (tp_t + fp_t) > 0 else 1.0
        r_t = tp_t / (tp_t + fn_t) if (tp_t + fn_t) > 0 else 0.0
        f1_t = (2.0 * p_t * r_t / (p_t + r_t)) if (p_t + r_t) > 0 else 0.0
        out["precision_severe_at_thr"] = round(float(p_t), 5)
        out["recall_severe_at_thr"] = round(float(r_t), 5)
        out["f1_severe_at_thr"] = round(float(f1_t), 5)
    return out


def align_probs(raw_probs: np.ndarray, model_names: dict | list | None, target_classes: list[str]) -> np.ndarray:
    if not model_names:
        return raw_probs
    if isinstance(model_names, dict):
        name_to_idx = {str(v): int(k) for k, v in model_names.items()}
    else:
        name_to_idx = {str(v): i for i, v in enumerate(model_names)}
    if not all(c in name_to_idx for c in target_classes):
        return raw_probs
    order = [name_to_idx[c] for c in target_classes]
    return raw_probs[:, order]


def predict_probs(model, items: list[tuple[Path, int]], class_names: list[str], imgsz: int, device: str, batch: int) -> np.ndarray:
    paths = [str(p) for p, _ in items]
    rows: list[np.ndarray] = []
    model_names = getattr(model, "names", None)
    for start in range(0, len(paths), max(1, batch)):
        chunk = paths[start : start + max(1, batch)]
        results = model.predict(chunk, imgsz=imgsz, device=device, batch=batch, verbose=False)
        for r in results:
            if model_names is None and getattr(r, "names", None):
                model_names = r.names
            vec = r.probs.data.detach().cpu().numpy().astype(float)
            rows.append(vec)
    raw = np.vstack(rows)
    return align_probs(raw, model_names, class_names)


def load_metadata(metadata_csv: Path) -> dict[str, dict]:
    if not metadata_csv.is_file():
        return {}
    out: dict[str, dict] = {}
    with metadata_csv.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            sid = (row.get("strip_id") or "").strip()
            if sid:
                out[sid] = row
    return out


def save_error_previews(
    items: list[tuple[Path, int]],
    y_true: np.ndarray,
    probs: np.ndarray,
    class_names: list[str],
    metadata_csv: Path,
    preview_dir: Path,
) -> Path | None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    y_pred = probs.argmax(axis=1)
    wrong_idx = [i for i in range(len(items)) if y_pred[i] != y_true[i]]
    if not wrong_idx:
        return None

    preview_dir.mkdir(parents=True, exist_ok=True)
    meta = load_metadata(metadata_csv)
    severe_idx = class_names.index("2_severe") if "2_severe" in class_names else len(class_names) - 1

    # Prioritize missed 2_severe cases (up to 4) + highest-confidence wrong predictions (up to 12 total)
    missed_sev = sorted(
        [i for i in wrong_idx if y_true[i] == severe_idx],
        key=lambda i: probs[i, y_pred[i]],
        reverse=True,
    )
    others = sorted(
        [i for i in wrong_idx if i not in missed_sev[:4]],
        key=lambda i: probs[i, y_pred[i]],
        reverse=True,
    )
    selected = (missed_sev[:4] + others)[:12]

    def caption_for(i: int) -> tuple[str, str]:
        p, t = items[i]
        pred = int(y_pred[i])
        prob_str = ", ".join(f"{c.split('_')[0]}:{probs[i, k]:.2f}" for k, c in enumerate(class_names))
        info = meta.get(p.stem, {})
        rbl = info.get("rbl_max")
        jaw = info.get("jaw")
        extra = f" | RBL={rbl}% ({jaw})" if rbl else ""
        title = f"{p.stem}{extra}"
        sub = f"true={class_names[t]}  pred={class_names[pred]} ({probs[i, pred]:.2f})\n[{prob_str}]"
        return title, sub

    for rank, idx in enumerate(selected, 1):
        p = items[idx][0]
        title, sub = caption_for(idx)
        fig, ax = plt.subplots(figsize=(3.6, 5.2), dpi=130)
        with Image.open(p) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_title(f"{title}\n{sub}", fontsize=8)
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(preview_dir / f"err_{rank:02d}_{p.stem}.png")
        plt.close(fig)

    grid_items = selected[:6]
    cols = min(3, len(grid_items))
    rows = (len(grid_items) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 4.9 * rows), dpi=140)
    axes_arr = np.atleast_1d(axes).ravel()
    for ax, idx in zip(axes_arr, grid_items):
        p = items[idx][0]
        title, sub = caption_for(idx)
        with Image.open(p) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_title(f"{title}\n{sub}", fontsize=8)
        ax.axis("off")
    for ax in axes_arr[len(grid_items) :]:
        ax.axis("off")
    fig.suptitle(f"Val errors (showing {len(grid_items)}/{len(wrong_idx)} misclassified)", fontsize=10)
    fig.tight_layout()
    grid_path = preview_dir / "val_errors_grid.png"
    fig.savefig(grid_path)
    plt.close(fig)
    return grid_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="runs/<name> (uses weights/best.pt), a .pt file, or an exported .onnx model")
    ap.add_argument("--data", required=True, help="Classification dataset root containing val/ and test/")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--final", action="store_true", help="required for --split test")
    ap.add_argument("--threshold", type=float, help="2_severe confidence threshold chosen on val")
    ap.add_argument("--tag", default="", help="suffix for the output file, e.g. onnx -> eval_val_onnx.json")
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--preview", action="store_true", help="save annotated val error previews")
    ap.add_argument("--reuse", action="store_true", help="reuse saved results when inputs match")
    a = ap.parse_args()

    if a.preview and a.split != "val":
        ap.error("--preview chỉ dùng cho val.")
    if a.split == "test" and not a.final:
        raise SystemExit("test is for the final model only: add --final (it will be logged in runs/TEST_LOG.txt)")

    run = Path(a.run)
    if (run / "weights" / "best.pt").exists():
        w, out_dir = run / "weights" / "best.pt", run
    elif run.exists():
        w = run
        out_dir = run.parent.parent if run.parent.name == "weights" else run.parent
    else:
        raise SystemExit(f"not found: {run}")

    data_root = Path(a.data).resolve()
    split_dir = data_root / a.split
    if not split_dir.is_dir():
        raise SystemExit(f"Không tìm thấy {split_dir}.")

    threshold = a.threshold
    threshold_path = out_dir / "threshold.json"
    if a.split == "test":
        if threshold_path.is_file():
            saved = read_json(threshold_path)
            chosen = saved.get("chosen", {}).get("conf")
            if chosen is None:
                raise SystemExit(f"Không thấy ngưỡng val trong {threshold_path}.")
            chosen = float(chosen)
            if threshold is not None and threshold != chosen:
                ap.error("--threshold khác ngưỡng đã chốt trên val trong threshold.json.")
            threshold = chosen
        elif threshold is None:
            raise SystemExit("Chọn ngưỡng trên val bằng calibrate.py trước, hoặc truyền --threshold đã chốt.")
    if threshold is not None and not 0.001 <= threshold <= 1.0:
        raise SystemExit("--threshold phải từ 0.001 đến 1.")

    output = out_dir / f"eval_{a.split}{'_' + a.tag if a.tag else ''}.json"
    device = str(a.device or default_device())
    inputs = {
        "weights_sha256": file_digest(w) if w.is_file() else None,
        "data_split_sha256": dir_split_digest(split_dir),
        "threshold": threshold,
        "imgsz_override": a.imgsz,
        "device": device,
        "preview": a.preview,
    }
    preview_dir = RUNS / "_val" / f"{out_dir.name}_val"
    if output.is_file() and (a.reuse or a.split == "test"):
        saved = read_json(output) if a.reuse else {}
        preview_exists = not a.preview or (preview_dir / "val_errors_grid.png").is_file()
        if (
            a.reuse
            and inputs["weights_sha256"]
            and saved.get("run") == out_dir.name
            and saved.get("split") == a.split
            and saved.get("inputs") == inputs
            and preview_exists
        ):
            print(f"Dùng lại số đo đã lưu ở {output}.")
            return
        if a.split == "test":
            ap.error(f"đã có {output}. Giữ kết quả test và kiểm tra checkpoint, dữ liệu và ngưỡng đã chốt.")
        ap.error(f"{output} có thiết lập khác hoặc thiếu ảnh xem trước. Chạy riêng và bỏ --reuse để đo lại val.")

    from ultralytics import YOLO

    model = YOLO(str(w), task="classify")
    ckpt = getattr(model, "ckpt", None) or {}
    if not isinstance(ckpt, dict):
        ckpt = {}
    imgsz = a.imgsz or int((ckpt.get("train_args") or {}).get("imgsz", 256))

    items, class_names = collect_split_items(split_dir)
    y_true = np.array([lbl for _, lbl in items], dtype=int)

    res = {
        "run": out_dir.name,
        "weights": str(w),
        "split": a.split,
        "imgsz": imgsz,
        "env": env_info(),
        "inputs": inputs,
    }
    if threshold is not None:
        res["threshold"] = threshold

    if a.split == "test":
        RUNS.mkdir(parents=True, exist_ok=True)
        with (RUNS / "TEST_LOG.txt").open("a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\t{out_dir.name}\tthreshold={threshold}\n")

    probs = predict_probs(model, items, class_names, imgsz=imgsz, device=device, batch=a.batch)
    severe_idx = class_names.index("2_severe") if "2_severe" in class_names else len(class_names) - 1
    metrics = compute_cls_metrics(y_true, probs, class_names, threshold=threshold, severe_idx=severe_idx)
    res.update(metrics)

    if a.split == "test":
        del res["curves"]

    print(
        f"{a.split}: macro_f1 {res['macro_f1']:.4f}  recall_severe {res['recall_severe']:.4f}  "
        f"acc {res['acc']:.4f}  qwk {res['qwk']:.4f}"
    )
    if threshold is not None:
        print(
            f"  at threshold={threshold:.4f}: P_severe {res['precision_severe_at_thr']:.4f}  "
            f"R_severe {res['recall_severe_at_thr']:.4f}  F1_severe {res['f1_severe_at_thr']:.4f}"
        )

    write_json(res, output)
    if a.preview:
        grid = save_error_previews(items, y_true, probs, class_names, data_root / "cls_metadata.csv", preview_dir)
        if grid:
            print(f"Ảnh lỗi trên val: {preview_dir} (lưới: {grid})")
    if a.split == "test":
        n = len((RUNS / "TEST_LOG.txt").read_text(encoding="utf-8").splitlines())
        if n > 1:
            print(f"NOTE: test has now been evaluated {n} times (runs/TEST_LOG.txt). Report that number honestly.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
