"""Prepare Day 18 DenPAR Stage-2 classification dataset (`cls_r0`) for Day 20 experiments.

Usage:
    python scripts/prepare_day18_cls.py --source path/to/day18_denpar_data.zip --out data/denpar_cls
    python scripts/prepare_day18_cls.py --source ../.../dataset/cls_r0 --out data/denpar_cls
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from common import IMG_EXT, write_json  # noqa: E402

SPLITS = ("train", "val", "test")
CLASSES = ("0_low", "1_moderate", "2_severe")
FILM_RE = re.compile(r"^(?:Training|Validation)_(\d+)_\d+")


def md5_bytes(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_film_map(metadata_csv: Path | None) -> dict[str, str]:
    if metadata_csv is None or not metadata_csv.is_file():
        return {}
    out: dict[str, str] = {}
    with metadata_csv.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            sid = (row.get("strip_id") or "").strip()
            fid = (row.get("film_id") or "").strip()
            if sid and fid:
                out[sid] = fid
    return out


def infer_film_id(path: Path, film_map: dict[str, str]) -> str | None:
    stem = path.stem
    if stem in film_map:
        return film_map[stem]
    m = FILM_RE.match(stem)
    return m.group(1) if m else None


def find_zip_cls_prefix(names: list[str]) -> tuple[str, str | None]:
    """Return (cls_root_prefix, metadata_entry_name) inside a zip archive."""
    meta = next((n for n in names if PurePosixPath(n).name == "cls_metadata.csv"), None)
    for n in names:
        parts = PurePosixPath(n).parts
        for i, part in enumerate(parts):
            if part == "cls_r0" and i + 1 < len(parts) and parts[i + 1] in SPLITS:
                return "/".join(parts[: i + 1]), meta
    for n in names:
        parts = PurePosixPath(n).parts
        if len(parts) >= 3 and parts[0] in SPLITS and parts[1] in CLASSES:
            return "", meta
    for n in names:
        parts = PurePosixPath(n).parts
        for i, part in enumerate(parts):
            if part in SPLITS and i + 1 < len(parts) and parts[i + 1] in CLASSES:
                return "/".join(parts[:i]), meta
    raise SystemExit("Không tìm thấy cấu trúc cls_r0/{train,val,test}/{0_low,1_moderate,2_severe} trong tệp zip.")


def extract_from_zip(source: Path, out: Path) -> None:
    with zipfile.ZipFile(source) as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        cls_prefix, meta_entry = find_zip_cls_prefix(names)
        prefix_parts = PurePosixPath(cls_prefix).parts if cls_prefix else ()
        copied = 0
        for name in names:
            p = PurePosixPath(name)
            if prefix_parts and p.parts[: len(prefix_parts)] != prefix_parts:
                continue
            rel = p.parts[len(prefix_parts) :]
            if len(rel) == 3 and rel[0] in SPLITS and rel[1] in CLASSES and p.suffix.lower() in IMG_EXT:
                dest = out / rel[0] / rel[1] / rel[2]
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(zf.read(name))
                copied += 1
        if copied == 0:
            raise SystemExit(f"Không trích xuất được ảnh nào từ {source}.")
        if meta_entry:
            (out / "cls_metadata.csv").write_bytes(zf.read(meta_entry))


def copy_from_dir(source: Path, out: Path) -> None:
    if (source / "cls_r0").is_dir():
        cls_root = source / "cls_r0"
        meta_candidate = source / "cls_metadata.csv"
    elif all((source / s).is_dir() for s in SPLITS):
        cls_root = source
        meta_candidate = source.parent / "cls_metadata.csv"
    else:
        raise SystemExit(f"{source} không chứa thư mục cls_r0/ hoặc train/val/test.")

    copied = 0
    for split in SPLITS:
        for cls in CLASSES:
            src_dir = cls_root / split / cls
            if not src_dir.is_dir():
                continue
            dst_dir = out / split / cls
            dst_dir.mkdir(parents=True, exist_ok=True)
            for img in sorted(src_dir.iterdir()):
                if img.is_file() and img.suffix.lower() in IMG_EXT:
                    shutil.copy2(img, dst_dir / img.name)
                    copied += 1
    if copied == 0:
        raise SystemExit(f"Không tìm thấy ảnh hợp lệ trong {cls_root}.")
    if meta_candidate.is_file():
        shutil.copy2(meta_candidate, out / "cls_metadata.csv")


def verify_splits(out: Path) -> dict:
    meta_path = out / "cls_metadata.csv"
    film_map = load_film_map(meta_path if meta_path.is_file() else None)
    counts: dict[str, dict[str, int]] = {}
    split_totals: dict[str, int] = {}
    md5_sets: dict[str, set[str]] = {}
    film_sets: dict[str, set[str]] = {}

    for split in SPLITS:
        counts[split] = {}
        md5_sets[split] = set()
        film_sets[split] = set()
        total = 0
        for cls in CLASSES:
            cls_dir = out / split / cls
            imgs = sorted(p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXT) if cls_dir.is_dir() else []
            counts[split][cls] = len(imgs)
            total += len(imgs)
            for p in imgs:
                md5_sets[split].add(md5_file(p))
                fid = infer_film_id(p, film_map)
                if fid is not None:
                    film_sets[split].add(fid)
        split_totals[split] = total
        if total == 0:
            raise SystemExit(f"Split {split!r} rỗng trong {out}.")

    md5_overlaps = {}
    film_overlaps = {}
    for a, b in itertools.combinations(SPLITS, 2):
        m_ov = sorted(md5_sets[a] & md5_sets[b])
        f_ov = sorted(film_sets[a] & film_sets[b])
        if m_ov:
            md5_overlaps[f"{a}-{b}"] = len(m_ov)
        if f_ov:
            film_overlaps[f"{a}-{b}"] = len(f_ov)

    summary = {
        "counts": counts,
        "split_totals": split_totals,
        "total_images": sum(split_totals.values()),
        "md5_overlap": sum(md5_overlaps.values()),
        "md5_overlap_pairs": md5_overlaps,
        "film_overlap": sum(film_overlaps.values()),
        "film_overlap_pairs": film_overlaps,
        "has_metadata": meta_path.is_file(),
    }
    write_json(summary, out / "split_check.json")
    if summary["md5_overlap"] > 0 or summary["film_overlap"] > 0:
        raise SystemExit(f"Phát hiện rò rỉ dữ liệu giữa các tập: {json.dumps(summary, ensure_ascii=False)}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="Path to day18_denpar_data.zip or directory containing cls_r0")
    ap.add_argument("--out", default=str(ROOT / "data" / "denpar_cls"), help="Destination dataset directory")
    ap.add_argument("--force", action="store_true", help="Replace destination if it already exists")
    args = ap.parse_args()

    source = Path(args.source).expanduser().resolve()
    out = Path(args.out).expanduser().resolve()
    if not source.exists():
        raise SystemExit(f"Không tìm thấy nguồn dữ liệu: {source}")

    if out.exists():
        has_content = any(out.iterdir())
        if has_content and not args.force:
            if (out / "split_check.json").is_file():
                print(f"Thư mục {out} đã sẵn sàng (dùng --force để giải nén lại).")
                return
            raise SystemExit(f"Thư mục {out} đã tồn tại và không rỗng. Truyền --force nếu muốn ghi đè.")
        if has_content and args.force:
            shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    if source.is_file() and source.suffix.lower() == ".zip":
        extract_from_zip(source, out)
    elif source.is_dir():
        copy_from_dir(source, out)
    else:
        raise SystemExit(f"Nguồn không hợp lệ (cần .zip hoặc thư mục): {source}")

    summary = verify_splits(out)
    print(f"Đã chuẩn bị {out}: {summary['split_totals']} (md5_overlap=0, film_overlap=0)")


if __name__ == "__main__":
    main()
