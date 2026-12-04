"""Plot classification training curves and val metric comparisons for Day 20.

    python scripts/plot_cls.py runs/base_s0
    python scripts/plot_cls.py runs/base_s0 runs/aug_s0 runs/wsd_s0 --out runs/compare_curves.png
    python scripts/plot_cls.py runs/base_s0 runs/aug_s0 --bars --out runs/val_bars.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from common import read_json  # noqa: E402
from plots import PALETTE, read_csv  # noqa: E402

COLS = {
    "train loss": "train/loss",
    "val loss": "val/loss",
    "val accuracy_top1": "metrics/accuracy_top1",
    "learning rate (lr/pg0)": "lr/pg0",
}


def diagnose_cls(r: dict[str, list[float]]) -> str:
    tl = r.get("train/loss")
    vl = r.get("val/loss")
    acc = r.get("metrics/accuracy_top1")
    lr = r.get("lr/pg0")
    if not (tl and vl and acc) or len(acc) < 3:
        return "too few epochs to diagnose"
    n = len(acc)
    tail = max(2, n // 4)
    best_ep = max(range(n), key=lambda i: acc[i]) + 1
    min_vl_ep = min(range(n), key=lambda i: vl[i]) + 1
    msgs = [f"best acc={max(acc):.4f} @ epoch {best_ep}/{n}", f"min val_loss={min(vl):.4f} @ epoch {min_vl_ep}"]
    if vl[-1] > min(vl) * 1.05 and tl[-1] < tl[-tail]:
        msgs.append("val loss rising while train loss falls (overfitting)")
    elif best_ep >= n - 1:
        msgs.append("still improving at final epoch")
    if lr:
        msgs.append(f"peak lr={max(lr):.6g}")
    return "; ".join(msgs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", help="png path (default: <first run>/n20_curves.png or n20_bars.png)")
    ap.add_argument("--bars", action="store_true", help="plot val metric bars from eval_val.json")
    ap.add_argument("--metric", default="macro_f1", help="primary metric in eval_val.json")
    ap.add_argument("--secondary", default="recall_severe", help="optional secondary metric in eval_val.json (empty to disable)")
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    runs = [Path(r) for r in a.runs]
    out = Path(a.out) if a.out else runs[0] / ("n20_bars.png" if a.bars else "n20_curves.png")
    out.parent.mkdir(parents=True, exist_ok=True)

    if a.bars:
        names = [r.name for r in runs]
        prim = [float(read_json(r / "eval_val.json")[a.metric]) for r in runs]
        sec = None
        if a.secondary:
            sec = [float(read_json(r / "eval_val.json")[a.secondary]) for r in runs]

        fig, ax = plt.subplots(figsize=(max(6.0, 1.25 * len(runs) + 2.0), 4.2), dpi=150)
        x = np.arange(len(runs))
        if sec is not None:
            w = 0.36
            b1 = ax.bar(x - w / 2, prim, w, color="#2b6cb0", label=a.metric)
            b2 = ax.bar(x + w / 2, sec, w, color="#c05621", label=a.secondary)
            for bar in b1:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.3f}", ha="center", fontsize=7.5)
            for bar in b2:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.3f}", ha="center", fontsize=7.5)
            top = max(max(prim), max(sec), 0.1)
            ax.legend(fontsize=8, loc="upper right")
        else:
            b1 = ax.bar(x, prim, 0.55, color="#2b6cb0", label=a.metric)
            for bar in b1:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.3f}", ha="center", fontsize=8)
            top = max(max(prim), 0.1)
        ax.set_xticks(x, names, rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("val score")
        ax.set_ylim(0, min(1.08, top * 1.18))
        ax.grid(axis="y", alpha=0.25)
        ax.set_title("Validation comparison across runs", fontsize=10)
        fig.tight_layout()
        fig.savefig(out)
        plt.close(fig)
        print("plot:", out)
        return

    fig, axs = plt.subplots(2, 2, figsize=(10, 6.2), dpi=150)
    for j, r in enumerate(runs):
        d = read_csv(r)
        ep = d.get("epoch", list(range(1, len(next(iter(d.values()))) + 1)))
        for ax, (title, col) in zip(axs.flat, COLS.items()):
            if col in d:
                ax.plot(ep, d[col], color=PALETTE[j % len(PALETTE)], lw=1.8, label=r.name)
                ax.set_title(title, fontsize=9)
                ax.grid(alpha=0.25)
        print(f"{r.name}: {diagnose_cls(d)}")
    axs[0, 0].legend(fontsize=7)
    for ax in axs[1]:
        ax.set_xlabel("epoch", fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    print("plot:", out)


if __name__ == "__main__":
    main()
