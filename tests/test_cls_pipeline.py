import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "scripts"))

import calibrate  # noqa: E402
import compare  # noqa: E402
import eval_cls  # noqa: E402
import plot_cls  # noqa: E402
import prepare_day18_cls  # noqa: E402
import verify  # noqa: E402

CLASSES = ["0_low", "1_moderate", "2_severe"]
DAY18_ZIP = ROOT.parent / "K5-L3-Track4-DAY18-NguyenBaoTrung-2A202604013-2DPerceptionVisionApp" / "build" / "day18_denpar_data.zip"


class ClsPipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()

    def cli(self, module, args, **overrides):
        stdout = io.StringIO()
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(sys, "argv", [module.__name__, *map(str, args)]))
            stack.enter_context(contextlib.redirect_stdout(stdout))
            stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
            for key, value in overrides.items():
                stack.enter_context(patch.object(module, key, value))
            res = module.main()
        return res, stdout.getvalue()

    def make_cls_dataset(self, name="denpar_cls"):
        ds = self.root / "data" / name
        for split in ("train", "val", "test"):
            for i, cls in enumerate(CLASSES):
                d = ds / split / cls
                d.mkdir(parents=True)
                for j in range(2):
                    color = (30 + i * 70, 50 + j * 40, 90 if split == "train" else 140 if split == "val" else 200)
                    Image.new("RGB", (32, 48), color).save(d / f"{split}_{i}_{j}.jpg")
        return ds

    def test_compute_cls_metrics_and_qwk(self):
        # 6 samples: 2 per class, 1 error: sample 2 (1_moderate) predicted as 0_low
        y_true = np.array([0, 0, 1, 1, 2, 2])
        probs = np.array([
            [0.85, 0.10, 0.05],
            [0.70, 0.20, 0.10],
            [0.60, 0.30, 0.10],  # wrong: pred 0
            [0.10, 0.80, 0.10],
            [0.05, 0.15, 0.80],
            [0.10, 0.35, 0.55],
        ])
        m = eval_cls.compute_cls_metrics(y_true, probs, CLASSES, threshold=0.50)
        # cm = [[2,0,0],[1,1,0],[0,0,2]]
        self.assertEqual(m["confusion_matrix"], [[2, 0, 0], [1, 1, 0], [0, 0, 2]])
        self.assertAlmostEqual(m["acc"], 5 / 6, places=5)
        # f1_0 = 2*(2/3)*1/(5/3) = 0.8, f1_1 = 2*1*(0.5)/1.5 = 2/3, f1_2 = 1.0 -> macro = (0.8+2/3+1)/3 = 0.82222
        self.assertAlmostEqual(m["macro_f1"], (0.8 + 2.0 / 3.0 + 1.0) / 3.0, places=4)
        self.assertAlmostEqual(m["recall_severe"], 1.0, places=5)
        self.assertGreater(m["qwk"], 0.8)
        self.assertEqual(len(m["curves"]["conf"]), 101)
        # Recall curve should be non-increasing as threshold increases
        rec_curve = m["curves"]["recall"]
        self.assertTrue(all(rec_curve[i] >= rec_curve[i + 1] for i in range(len(rec_curve) - 1)))
        self.assertAlmostEqual(m["recall_severe_at_thr"], 1.0, places=5)
        self.assertAlmostEqual(m["precision_severe_at_thr"], 1.0, places=5)

    def test_calibrate_and_compare_and_verify_integration(self):
        ds = self.make_cls_dataset()
        runs = self.root / "runs"

        def write_run(name: str, probs_val: np.ndarray, y_val: np.ndarray):
            r = runs / name
            (r / "weights").mkdir(parents=True)
            (r / "weights" / "best.pt").write_bytes(b"fake-weights")
            (r / "results.csv").write_text(
                "epoch,train/loss,val/loss,metrics/accuracy_top1,lr/pg0\n"
                "1,0.9,0.8,0.6,0.0005\n2,0.6,0.65,0.75,0.001\n",
                encoding="utf-8",
            )
            metrics = eval_cls.compute_cls_metrics(y_val, probs_val, CLASSES)
            payload = {"run": name, "split": "val", "imgsz": 256, **metrics}
            (r / "eval_val.json").write_text(json.dumps(payload), encoding="utf-8")

        y_val = np.array([0, 0, 1, 1, 2, 2])
        p_base = np.array([
            [0.8, 0.1, 0.1],
            [0.7, 0.2, 0.1],
            [0.6, 0.3, 0.1],
            [0.2, 0.7, 0.1],
            [0.1, 0.6, 0.3],
            [0.1, 0.2, 0.7],
        ])
        p_aug = np.array([
            [0.9, 0.05, 0.05],
            [0.85, 0.10, 0.05],
            [0.10, 0.80, 0.10],
            [0.15, 0.75, 0.10],
            [0.05, 0.10, 0.85],
            [0.05, 0.15, 0.80],
        ])
        for s in (0, 1, 2):
            write_run(f"base_s{s}", p_base, y_val)
            write_run(f"aug_s{s}", p_aug, y_val)
        for cfg in ("wsd", "lpft", "wd"):
            write_run(f"{cfg}_s0", p_base, y_val)

        # Calibrate on val of aug_s0
        self.cli(calibrate, [runs / "aug_s0", "--rule", "recall", "--target", "0.85"])
        self.assertTrue((runs / "aug_s0" / "threshold.json").is_file())
        chosen_thr = json.loads((runs / "aug_s0" / "threshold.json").read_text(encoding="utf-8"))["chosen"]["conf"]

        # Compare paired seeds on macro_f1 and recall_severe
        for metric in ("macro_f1", "recall_severe"):
            self.cli(compare, ["--a", runs / "base_s*", "--b", runs / "aug_s*", "--metric", metric], RUNS=runs)
        cmp_files = sorted(p.name for p in runs.glob("compare_*.json"))
        self.assertEqual(len(cmp_files), 2)

        # Test guardrails in eval_cls.py
        final_run = runs / "aug_s0"
        with patch("ultralytics.YOLO", return_value=SimpleNamespace(ckpt={}, names={0: "0_low", 1: "1_moderate", 2: "2_severe"})):
            with self.assertRaises(SystemExit):
                self.cli(eval_cls, [final_run, "--data", ds, "--split", "test"], RUNS=runs, env_info=lambda: {}, default_device=lambda: "cpu")

        # Mock predict_probs for test run
        fake_probs = np.tile(np.array([[0.8, 0.1, 0.1], [0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.8, 0.1], [0.05, 0.1, 0.85], [0.05, 0.1, 0.85]]), (1, 1))
        fake_model = SimpleNamespace(ckpt={"train_args": {"imgsz": 256}}, names={0: "0_low", 1: "1_moderate", 2: "2_severe"})
        overrides = {"RUNS": runs, "env_info": lambda: {}, "default_device": lambda: "cpu"}
        with patch("ultralytics.YOLO", return_value=fake_model), patch.object(eval_cls, "predict_probs", return_value=fake_probs):
            # Mismatched --threshold must fail
            with self.assertRaises(SystemExit):
                self.cli(eval_cls, [final_run, "--data", ds, "--split", "test", "--final", "--threshold", 0.12], **overrides)
            # Valid test run
            self.cli(eval_cls, [final_run, "--data", ds, "--split", "test", "--final", "--reuse"], **overrides)
            # Reuse must not append a second line to TEST_LOG.txt
            self.cli(eval_cls, [final_run, "--data", ds, "--split", "test", "--final", "--reuse"], **overrides)

        test_log = (runs / "TEST_LOG.txt").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(test_log), 1)
        eval_test = json.loads((final_run / "eval_test.json").read_text(encoding="utf-8"))
        self.assertNotIn("curves", eval_test)
        self.assertEqual(eval_test["threshold"], chosen_thr)

        # Build valid REPORT.md and verify with verify.py
        run_names = ["base_s0", "base_s1", "base_s2", "aug_s0", "aug_s1", "aug_s2", "wsd_s0", "lpft_s0", "wd_s0"]
        table = "| Run | Thay đổi | Giả thuyết | macro_f1 | recall_severe | Phút | Kết luận |\n|---|---|---|---|---|---|---|\n" + "\n".join(
            f"| {n} | x | y | 0.8 | 0.8 | 1.0 | ok |" for n in run_names
        )
        headings = ["Bài toán", "Baseline", "Chẩn đoán", "Thí nghiệm", "So sánh", "Ngưỡng", "Test", "Hạn chế", "Cách chạy"]
        parts = ["# QA Test · Lab N20"]
        for h in headings:
            if h == "Thí nghiệm":
                parts.append(f"## {h}\n{table}")
            elif h == "So sánh":
                parts.append(f"## {h}\nBaseline: base\nCấu hình chốt: aug\n")
            elif h == "Test":
                parts.append(f"## {h}\n1 lần trên aug_s0.")
            else:
                parts.append(f"## {h}\nNội dung đầy đủ optimizer AdamW lr0=0.001.")
        (self.root / "REPORT.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")

        status, output = self.cli(verify, [], ROOT=self.root)
        self.assertEqual(status, 0, output)

    def test_plot_cls_curves_and_bars(self):
        runs = self.root / "runs"
        for name, val in (("base_s0", 0.72), ("aug_s0", 0.78)):
            r = runs / name
            r.mkdir(parents=True)
            (r / "results.csv").write_text(
                "epoch,train/loss,val/loss,metrics/accuracy_top1,lr/pg0\n"
                "1,1.0,0.9,0.55,0.0003\n2,0.8,0.75,0.68,0.0008\n3,0.6,0.78,0.74,0.0004\n",
                encoding="utf-8",
            )
            (r / "eval_val.json").write_text(json.dumps({"macro_f1": val, "recall_severe": val + 0.05}), encoding="utf-8")

        self.cli(plot_cls, [runs / "base_s0", runs / "aug_s0"])
        self.assertTrue((runs / "base_s0" / "n20_curves.png").is_file())
        self.cli(plot_cls, [runs / "base_s0", runs / "aug_s0", "--bars", "--out", runs / "val_bars.png"])
        self.assertTrue((runs / "val_bars.png").is_file())

    def test_prepare_day18_cls_synthetic_zip_and_leakage_guard(self):
        zpath = self.root / "mock.zip"
        out = self.root / "out_cls"
        with ZipFile(zpath, "w") as zf:
            for split, film_base in (("train", 100), ("val", 200), ("test", 300)):
                for i, cls in enumerate(CLASSES):
                    buf = io.BytesIO()
                    Image.new("RGB", (24, 32), (film_base, i * 60, 40)).save(buf, format="JPEG")
                    prefix = "Training" if split != "test" else "Validation"
                    zf.writestr(f"dataset/cls_r0/{split}/{cls}/{prefix}_{film_base + i}_0.jpg", buf.getvalue())
        self.cli(prepare_day18_cls, ["--source", zpath, "--out", out])
        info = json.loads((out / "split_check.json").read_text(encoding="utf-8"))
        self.assertEqual(info["split_totals"], {"train": 3, "val": 3, "test": 3})
        self.assertEqual(info["md5_overlap"], 0)
        self.assertEqual(info["film_overlap"], 0)

        # Duplicate image across train and val must trigger leakage error
        leak_zip = self.root / "leak.zip"
        with ZipFile(leak_zip, "w") as zf:
            buf = io.BytesIO()
            Image.new("RGB", (24, 32), (10, 20, 30)).save(buf, format="JPEG")
            raw = buf.getvalue()
            for split in ("train", "val", "test"):
                for cls in CLASSES:
                    zf.writestr(f"dataset/cls_r0/{split}/{cls}/Training_999_0.jpg", raw)
        with self.assertRaises(SystemExit):
            self.cli(prepare_day18_cls, ["--source", leak_zip, "--out", self.root / "leak_out"])

    def test_prepare_day18_cls_real_zip(self):
        if not DAY18_ZIP.is_file():
            self.skipTest(f"Real Day 18 zip not present at {DAY18_ZIP}")
        out = self.root / "real_cls"
        self.cli(prepare_day18_cls, ["--source", DAY18_ZIP, "--out", out])
        info = json.loads((out / "split_check.json").read_text(encoding="utf-8"))
        self.assertEqual(info["split_totals"], {"train": 1319, "val": 315, "test": 361})
        self.assertEqual(info["md5_overlap"], 0)
        self.assertEqual(info["film_overlap"], 0)
        self.assertTrue((out / "cls_metadata.csv").is_file())

    def test_notebook_valid_json_and_syntax(self):
        nb_path = ROOT / "notebooks" / "n20_day18_cls_colab.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 12)
        for idx, cell in enumerate(code_cells):
            src = "".join(cell["source"])
            compile(src, f"{nb_path.name}:cell_{idx}", "exec")


if __name__ == "__main__":
    unittest.main()
