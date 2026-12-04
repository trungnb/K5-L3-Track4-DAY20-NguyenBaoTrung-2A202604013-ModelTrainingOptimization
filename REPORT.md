# Nguyễn Bảo Trung (2A202604013) · Lab N20

## 1. Bài toán và dữ liệu

- **Nguồn dữ liệu & license:** Kế thừa bộ ảnh dải vách kẽ răng `cls_r0` từ Day 18, dẫn xuất từ tập X-quang cận chóp nha chu công khai **DenPAR** (Rasnayaka et al., *Scientific Data* 12:1615, 2025, DOI `10.1038/s41597-025-05906-9`, giấy phép **CC BY 4.0**). Ảnh gốc đã ẩn danh hoàn toàn; mỗi ảnh `448 × 704` phủ mờ 20% hai mask răng kề nhau (lam/vàng) và giữ nguyên 100% giá trị xám vùng xương ổ kẽ răng.
- **Bài toán & metric:** Phân loại 3 mức tiêu xương ổ răng kẽ răng `%RBL` (`0_low: < 15%`, `1_moderate: 15–33%`, `2_severe: > 33%`).
  - **Metric chính:** `macro_f1` (đo cân bằng cả 3 lớp khi lớp đa số `0_low` chiếm ~45% và lớp nặng `2_severe` chiếm ~25%).
  - **Metric phụ:** `recall_severe` (`Recall(>33%)`), kết hợp theo dõi `acc`, `qwk` (Quadratic Weighted Kappa), và `precision_severe` để tránh đánh đổi.
- **Chia tập sạch không rò rỉ (`scripts/prepare_day18_cls.py`):** Chia theo `film_id` (mọi vách của cùng phim nằm chung một tập; `DenPAR/Testing` 200 phim giữ đóng băng tuyệt đối bên ngoài):
  - `Lab-Train`: **1.319** vách (`590` `0_low` / `396` `1_moderate` / `333` `2_severe`, 514 phim từ 80% `DenPAR/Training` sạch).
  - `Lab-Val`: **315** vách (`160` / `85` / `70`, 128 phim từ 20% `DenPAR/Training` sạch).
  - `Lab-Test`: **361** vách (`153` / `122` / `86`, 150 phim `DenPAR/Validation`).
  - Kiểm tra tự động xác nhận **`md5_overlap = 0`** và **`film_overlap = 0`** giữa cả 3 tập.
- **Người dùng & chi phí sai:** Bác sĩ Răng Hàm Mặt sàng lọc nhanh phim X-quang cận chóp. Lỗi **bỏ sót** (`FN`) ca tiêu xương nặng `2_severe (> 33%)` đắt hơn báo nhầm (`FP`), vì có thể bỏ lỡ chỉ định điều trị nha chu sớm.

## 2. Baseline

- **Cấu hình `base_s0`:** Model `yolo26n-cls.pt`, `epochs=30`, `imgsz=256`, `batch=32`, `optimizer=AdamW`, `lr0=0.001`, `flipud=0.0` (bảo toàn hướng thân–chóp răng), `fliplr=0.5`, lịch LR linear mặc định, `weight_decay=0.0005`, augmentation mặc định Ultralytics (`erasing=0.4`, `auto_augment=randaugment`, `hsv_h=0.015`, `hsv_s=0.7`, `hsv_v=0.4`, `scale=0.5`).
- **Optimizer & LR thật sự trong log (`runs/base_s0/results.csv`):** `AdamW`, đỉnh **`lr/pg0 = 0.000927`** ở epoch 3 (thấp hơn `lr0=0.001` do lịch linear giảm song song trong warmup 3 epoch), sau đó giảm tuyến tính về `4.3e-5` ở epoch 30. *(Đặt tường minh `optimizer=AdamW lr0=0.001` cho mọi run để tránh bẫy `optimizer=auto` bỏ qua `lr0` — ở Day 18 `auto` từng chọn đỉnh `0.001347`.)*
- **Thiết bị & thời gian:** Google Colab `Tesla T4` (`Python 3.13.16`, `torch 2.14.1+cu130`, `ultralytics 8.4.226`), **`7.41` phút/run**.
- **Số đo trên `Lab-Val` (`base_s0`):** `macro_f1 = 0.7742`, `recall_severe = 0.8286`, `precision_severe = 0.8169`, `f1_severe = 0.8227`, `acc = 0.7905`, `qwk = 0.8160`.
- **Lệnh chạy lại:**

```bash
python tools/train.py --name base_s0 data=data/denpar_cls model=yolo26n-cls.pt epochs=30 imgsz=256 batch=32 optimizer=AdamW lr0=0.001 flipud=0.0 fliplr=0.5 seed=0
python scripts/eval_cls.py runs/base_s0 --data data/denpar_cls --preview
```

## 3. Chẩn đoán

![Đường cong huấn luyện base_s0](runs/base_s0/n20_curves.png)

- **Đọc đường cong (`base_s0`):** `val/loss` chạm đáy **`0.4951`** và `accuracy_top1` đạt đỉnh **`0.7905`** ngay tại **epoch 14/30**; từ epoch 15 đến 30, `train/loss` tiếp tục giảm từ `0.61` xuống `0.4314` nhưng `val/loss` tăng trở lại lên **`0.6051`** và `accuracy_top1` tụt về `0.7556`. Đây là dấu hiệu **overfitting rõ rệt ở nửa sau**, trong khi nửa đầu học khá nhanh nhưng vẫn còn nhiễu mạnh ở lớp trung gian.
- **Confusion matrix trên `Lab-Val` (hàng = nhãn thật, cột = dự đoán):** `[[135, 23, 2], [18, 56, 11], [1, 11, 58]]` — yếu nhất là lớp **`1_moderate`** (`F1 = 0.6400`, `P = 0.6222`, `R = 0.6588`), bị nhầm nhiều về `0_low` (`18/85`) và lên `2_severe` (`11/85`); lớp `2_severe` bỏ sót `12/70` ca (`11` ca rơi về `1_moderate`, `1` ca rơi về `0_low`).

![Lưới 6 ca lỗi trên val của base_s0](figures/val_errors/val_errors_grid.png)

- **Phân tích 3 ảnh lỗi trên `Lab-Val` (`base_s0`):**
  1. `Training_733_3` (`lower`, `rblA=39.2%`, `rblB=-0.6%`, `rbl_max=39.2%`): nhãn thật `2_severe`, model đoán **`0_low` (`0.90`)** `[0:0.90, 1:0.09, 2:0.01]`. Răng nghiêng xếp chồng làm một phía lành hoàn toàn (`-0.6%`) lấn át phía tiêu xương nặng (`39.2%`).
  2. `Training_847_1` (`lower`, `rblA=33.6%`, `rblB=31.3%`, `rbl_max=33.6%`): nhãn thật `2_severe`, model đoán **`1_moderate` (`0.85`)** `[0:0.02, 1:0.85, 2:0.14]`. Ca nằm sát biên cắt `33%` (`min_dist = 0.6` điểm %, phía còn lại `31.3% < 33%`).
  3. `Training_1198_2` (`lower`, `rblA=14.0%`, `rblB=39.5%`, `rbl_max=39.5%`): nhãn thật `2_severe`, model đoán **`1_moderate` (`0.80`)** `[0:0.18, 1:0.80, 2:0.02]`. Tiêu xương bất đối xứng mạnh giữa hai răng (`14.0%` vs `39.5%`), model trung bình hoá thành mức vừa.
- **4 giả thuyết kiểm được (mỗi kỹ thuật đổi 1 yếu tố so với `base_s0`):**
  - **H1 (`aug`):** Tắt `RandomErasing`, `RandAugment`, dịch hue/saturation và giảm `scale` (`0.5 → 0.1`) để giữ nguyên 2 mốc CEJ–chóp răng và màu mask, kỳ vọng giảm nhầm do cắt mất chóp/CEJ hoặc che vùng xương.
  - **H2 (`wsd`):** Đổi lịch LR từ linear sang Warmup-Stable-Decay (`--schedule wsd --decay 0.2`) để giữ LR ổn định lâu hơn trước khi hạ nhanh ở 20% cuối, kiểm xem lịch linear có hạ LR quá sớm quanh epoch 14 hay không.
  - **H3 (`lpft`):** Đóng băng 10 tầng backbone trong 8 epoch đầu rồi fine-tune toàn mạng 22 epoch với `0.1× lr0`, kiểm xem fine-tune toàn bộ từ đầu có làm hỏng đặc trưng pretrained hay không.
  - **H4 (`wd`):** Tăng `weight_decay` từ `0.0005` lên `0.01`, kiểm xem regularization L2 mạnh hơn có chặn được nhịp tăng `val/loss` sau epoch 14 hay không.

## 4. Thí nghiệm

Metric chính trên `val`: **`macro_f1`**; Metric phụ trên `val`: **`recall_severe`**.

| Run | Thay đổi so với baseline | Giả thuyết kiểm | macro_f1 | recall_severe | Phút | Kết luận |
|---|---|---|---:|---:|---:|---|
| `base_s0` | — (`AdamW lr0=0.001`, peak LR `0.000927`) | — | 0.77419 | 0.82857 | 7.41 | Baseline mạnh, overfit sau ep 14 |
| `aug_s0` | `erasing=0.0 auto_augment=None hsv_h=0.0 hsv_s=0.0 scale=0.1` | H1: giữ nguyên giải phẫu & màu mask | 0.68853 | 0.85714 | 6.98 | **Thất bại nặng** (`-0.0857`): `train/loss → 0.0039`, `val/loss → 1.4550` (ghi nhớ train) |
| `wsd_s0` | `--schedule wsd --decay 0.2` (peak LR `0.001`) | H2: lịch WSD giữ ổn định trước khi decay | 0.75545 | 0.81429 | 7.19 | Cao nhất trong 4 kỹ thuật; `val/loss` cuối thấp hơn (`0.5572`), `prec_severe=0.8636` |
| `lpft_s0` | `--lpft 8 --freeze-layers 10 --ft-lr-mult 0.1` | H3: đóng băng backbone 8 ep rồi FT `0.1× lr0` | 0.72967 | 0.74286 | 7.45 | **Thất bại** (`-0.0445`): stage 2 `lr0=0.0001` hội tụ yếu (`end_tl=0.5917`, underfit) |
| `wd_s0` | `weight_decay=0.01` | H4: tăng L2 chống overfit sau ep 14 | 0.74994 | 0.81429 | 7.46 | **Không cải thiện** (`-0.0243`): `val/loss` vẫn tăng (`0.5462 → 0.6332`) |
| `base_s1` | Baseline seed 1 | Ghép cặp seed 1 | 0.76042 | 0.82857 | 7.39 | Ổn định quanh `0.760` |
| `base_s2` | Baseline seed 2 | Ghép cặp seed 2 | 0.74887 | 0.87143 | 7.41 | `recall_severe` cao (`0.871`) |
| `wsd_s1` | WSD seed 1 | Ghép cặp seed 1 cho `wsd` | 0.73976 | 0.72857 | 7.27 | Thấp hơn `base_s1` cả 2 metric |
| `wsd_s2` | WSD seed 2 | Ghép cặp seed 2 cho `wsd` | 0.75240 | 0.77143 | 7.25 | Nhỉnh nhẹ `macro_f1` (+0.0035) nhưng tụt `recall_severe` (`-0.1000`) |

![So sánh val giữa các run ghép cặp](runs/val_bars.png)

- **Giải thích vì sao cả 4 kỹ thuật đều không vượt `base_s0`:**
  - `aug_s0` là phát hiện ngược kỳ vọng rõ nhất: bỏ đồng thời `RandAugment`, `RandomErasing` và thu hẹp `scale=0.1` trên tập train chỉ có 1.319 ảnh làm mất nguồn regularization chính; `train/loss` sụp về `0.0039` ngay ở cuối train trong khi `val/loss` vọt lên `1.4550` (`best_acc` sớm từ epoch 4). *(Lưu ý: `aug_s0` thay đổi đồng thời nhóm augmentation giải phẫu thay vì giữ `randaugment`/`erasing` tách riêng — cần tách lẻ ở bước tiếp theo.)*
  - `lpft_s0` dùng đặc trưng backbone pretrained ImageNet đóng băng 8 epoch rồi mở khoá với `lr0 = 0.0001` quá nhỏ cho 22 epoch còn lại, không đủ thích nghi từ ảnh tự nhiên sang X-quang nha khoa (`end_tl = 0.5917`, `min_vl = 0.5993`).
  - `wsd_s0` giữ `val/loss` cuối thấp hơn `base_s0` (`0.5572` vs `0.6051`) và đẩy `precision_severe` lên `0.8636` (`f1_severe = 0.8382`), nên là ứng viên cao nhất trong 4 kỹ thuật để đem đối chứng ghép cặp 3 seed với `base`.

## 5. So sánh công bằng

Baseline: base
Cấu hình chốt: wsd

Đối chiếu **3 seed ghép cặp (`[0, 1, 2]`)** trên `Lab-Val` bằng `tools/compare.py`:

```text
metric: macro_f1 (val)   pairs: 3 seeds [0, 1, 2]
  seed 0:  A 0.7742  B 0.7555  B-A -0.0187
  seed 1:  A 0.7604  B 0.7398  B-A -0.0207
  seed 2:  A 0.7489  B 0.7524  B-A +0.0035
mean B-A -0.0120   [min, max] of 3 paired differences [-0.0207, +0.0035] (too few seeds for a CI)   sign-flip p = 0.500 (smallest possible with n=3: 0.250)
verdict: not enough evidence either way: the interval crosses 0 (this is NOT 'the same')
```

```text
metric: recall_severe (val)   pairs: 3 seeds [0, 1, 2]
  seed 0:  A 0.8286  B 0.8143  B-A -0.0143
  seed 1:  A 0.8286  B 0.7286  B-A -0.1000
  seed 2:  A 0.8714  B 0.7714  B-A -0.1000
mean B-A -0.0714   [min, max] of 3 paired differences [-0.1000, -0.0143] (too few seeds for a CI)   sign-flip p = 0.250 (smallest possible with n=3: 0.250)
verdict: B worse
```

- **Đọc trung thực kết quả ghép cặp:**
  - Về **`macro_f1`**, 2/3 seed âm và 1/3 seed dương nhẹ (`+0.0035`), khoảng `[-0.0207, +0.0035]` cắt 0 (`p = 0.500`, với `n=3` thì `p` nhỏ nhất có thể là `0.250`), tức **chưa đủ bằng chứng** khẳng định khác biệt theo chiều nào (và **không** kết luận hai cấu hình như nhau).
  - Về metric phụ **`recall_severe`**, `wsd` **thấp hơn `base` ở cả 3/3 seed** (`mean = -0.0714`, `[-0.1000, -0.0143]`, `p = 0.250`). Dù `wsd` tăng `precision_severe` (`0.85–0.87` vs `0.81–0.82`), nó đánh đổi làm giảm độ nhạy bắt ca nặng. Do đó **bằng chứng ghép cặp không ủng hộ thay `base` bằng `wsd` trong thực tế**; `wsd_s0` được giữ làm cấu hình đại diện kỹ thuật thắng vòng `seed=0` để hoàn tất quy trình hiệu chỉnh ngưỡng và đo test một lần.

## 6. Ngưỡng

![Đường cong Precision, Recall, F1 theo ngưỡng trên val của wsd_s0](runs/wsd_s0/threshold.png)

- **Quy tắc chọn trên `Lab-Val` (`wsd_s0`):** Vì bỏ sót tiêu xương nặng `2_severe` đắt hơn báo nhầm, dùng `tools/calibrate.py runs/wsd_s0 --rule recall --target 0.85` trên xác suất `p(2_severe)` của `val`.
- **So sánh ngưỡng chọn vs mặc định thư viện (`0.25`):**
  - **Ngưỡng chọn trên val:** **`0.39`** → `Precision(2_severe) = 0.8696`, `Recall(2_severe) = 0.8571` (`target_met = true`), nâng `Recall` so với argmax (`0.8143`) mà vẫn giữ `Precision` cao hơn mặc định.
  - **Mặc định `0.25`:** `Precision(2_severe) = 0.8049`, `Recall(2_severe) = 0.9429` (bắt nhạy hơn nhưng tăng báo động giả đáng kể).
- **Khuyến nghị cho bác sĩ ở mục 1:** Dùng ngưỡng **`0.39`** khi muốn cân bằng độ nhạy sàng lọc (`R ≥ 0.85`) và số ca báo nhầm (`P ~ 0.87`); chỉ hạ về `0.25` nếu cơ sở có bác sĩ đọc lại toàn bộ ca dương tính.

## 7. Test (một lần)

- **Số lượt đo test:** **`1 lần`** (xác nhận trong `runs/TEST_LOG.txt`: `2026-12-04 05:36:19	wsd_s0	threshold=0.39`).
- **Kết quả `wsd_s0` + ngưỡng `0.39` trên `Lab-Test` (`361` vách, `150` phim):**
  - Tổng thể (argmax): `macro_f1 = 0.6531`, `acc = 0.6759`, `qwk = 0.6740`, `recall_severe = 0.6512`, `precision_severe = 0.7671`, `f1_severe = 0.7044`. Confusion matrix: `[[139, 12, 2], [58, 49, 15], [10, 20, 56]]`.
  - Tại ngưỡng khóa **`0.39`**: `recall_severe_at_thr = 0.6861` (+3.49 điểm % so với argmax), `precision_severe_at_thr = 0.7564`, `f1_severe_at_thr = 0.7195`.
- **Đối chiếu Test vs Val:** `macro_f1` giảm từ `0.7555` (`val`) xuống `0.6531` (`test`), `recall_severe` (argmax) giảm từ `0.8143` xuống `0.6512`. Nguyên nhân chính là độ lệch phân phối giữa `DenPAR/Training` (nguồn của `Lab-Train/Val`) và `DenPAR/Validation` (`Lab-Test`), tập trung ở lớp trung gian `1_moderate` (`122` vách, chỉ đúng `49`, bị kéo sang `0_low` tới `58` ca). So với Day 18 `R0` trên chính `Lab-Test`, `wsd_s0` có `macro_f1` nhỉnh nhẹ (`0.6531` vs `0.6445`) nhưng `recall_severe` thấp hơn (`0.6512` vs `0.6977`).
- **Mở rộng triển khai (Bonus — Export ONNX & đo trên `Lab-Val`, không chạm lại `test`):** Export `runs/wsd_s0/weights/best.pt` (`3.042 MB`) sang ONNX FP32 (`5.881 MB`, `runs/wsd_s0/eval_val_onnx.json`). Trên `Lab-Val`: `macro_f1 = 0.7555`, `recall_severe = 0.8143`, `acc = 0.7873` (**sai lệch `0.00000`** so với `.pt`); độ trễ CPU đơn ảnh (`n=100`, warmup 10) giảm từ **`17.554 ms/ảnh`** (median `17.265`, p95 `18.860`) xuống **`12.968 ms/ảnh`** (median `12.519`, p95 `15.409`), **nhanh hơn `1.354×`** mà không tụt recall.

## 8. Hạn chế và bước tiếp

- **Lịch sử tập test & độ dài chuỗi seed:** `Lab-Test` (`DenPAR/Validation`) từng được đo 1 lần ở Day 18; trong bài này mọi chẩn đoán, chọn mô hình và hiệu chỉnh ngưỡng đều làm hoàn toàn trên `Lab-Val` và đo `Lab-Test` đúng 1 lần (`DenPAR/Testing` vẫn đóng băng tuyệt đối). Với **3 seed** ghép cặp, ta thấy được hướng và biên độ dao động nhưng `p` nhỏ nhất là `0.250` (chưa đủ ≥ 5 seed cho 95% bootstrap CI).
- **Nút thắt tiền xử lý & tính đơn yếu tố:** Pipeline Ultralytics vẫn chạy `CenterCrop(256)` trên dải `448 × 704`, cắt bớt phần CEJ/chóp; đồng thời nhánh `aug_s0` tắt cùng lúc nhiều augmentation nên chưa tách riêng được tác dụng của `scale` so với `randaugment` hay `erasing`. Ngoài ra, `base` với `AdamW lr0=0.001` đã rất sát ngưỡng trần của kiến trúc `yolo26n-cls` trên ảnh crop hiện tại nên 4 thay đổi đơn lẻ đều không vượt được `base_s0`.
- **Nếu có thêm 20 giờ GPU hoặc 500 ảnh có nhãn:**
  1. Với 20 giờ GPU: thay `CenterCrop(256)` bằng pad vuông (letterbox) giữ trọn chiều dài răng, giữ `randaugment`/`scale` ở mức nhẹ, kết hợp hàm mất mát thứ tự (ordinal/continuous `%RBL` regression), và chạy ≥ 5 seed ghép cặp để tính 95% bootstrap CI.
  2. Với 500 ảnh có nhãn: ưu tiên bổ sung mẫu `1_moderate` quanh biên `15%–33%` và các ca tiêu xương bất đối xứng hai phía từ nhiều máy X-quang khác nhau.

## 9. Cách chạy lại

- **Môi trường đã chạy:** Google Colab `Tesla T4` (`Python 3.13.16`, `torch 2.14.1+cu130`, `ultralytics 8.4.226`, `onnx`, `onnxruntime`).
- **Mã và notebook tự viết trong fork:** [scripts/prepare_day18_cls.py](scripts/prepare_day18_cls.py), [scripts/eval_cls.py](scripts/eval_cls.py), [scripts/plot_cls.py](scripts/plot_cls.py), [scripts/benchmark_onnx.py](scripts/benchmark_onnx.py), [notebooks/n20_day18_cls_colab.ipynb](notebooks/n20_day18_cls_colab.ipynb).

```bash
pip install -r requirements.txt onnx onnxruntime

# 1. Chuẩn bị dữ liệu cls_r0 sạch không rò rỉ (từ day18_denpar_data.zip)
python scripts/prepare_day18_cls.py --source path/to/day18_denpar_data.zip --out data/denpar_cls

# 2. Baseline + 4 kỹ thuật (seed 0)
python tools/train.py --name base_s0 data=data/denpar_cls model=yolo26n-cls.pt epochs=30 imgsz=256 batch=32 optimizer=AdamW lr0=0.001 flipud=0.0 fliplr=0.5 seed=0
python scripts/eval_cls.py runs/base_s0 --data data/denpar_cls --preview
python scripts/plot_cls.py runs/base_s0

python tools/train.py --name aug_s0 data=data/denpar_cls model=yolo26n-cls.pt epochs=30 imgsz=256 batch=32 optimizer=AdamW lr0=0.001 flipud=0.0 fliplr=0.5 erasing=0.0 auto_augment=None hsv_h=0.0 hsv_s=0.0 scale=0.1 seed=0
python scripts/eval_cls.py runs/aug_s0 --data data/denpar_cls

python tools/train.py --name wsd_s0 --schedule wsd --decay 0.2 data=data/denpar_cls model=yolo26n-cls.pt epochs=30 imgsz=256 batch=32 optimizer=AdamW lr0=0.001 flipud=0.0 fliplr=0.5 seed=0
python scripts/eval_cls.py runs/wsd_s0 --data data/denpar_cls

python tools/train.py --name lpft_s0 --lpft 8 --freeze-layers 10 --ft-lr-mult 0.1 data=data/denpar_cls model=yolo26n-cls.pt epochs=30 imgsz=256 batch=32 optimizer=AdamW lr0=0.001 flipud=0.0 fliplr=0.5 seed=0
python scripts/eval_cls.py runs/lpft_s0 --data data/denpar_cls

python tools/train.py --name wd_s0 data=data/denpar_cls model=yolo26n-cls.pt epochs=30 imgsz=256 batch=32 optimizer=AdamW lr0=0.001 flipud=0.0 fliplr=0.5 weight_decay=0.01 seed=0
python scripts/eval_cls.py runs/wd_s0 --data data/denpar_cls

# 3. Ghép cặp thêm seed 1, 2 cho base và wsd
for s in 1 2; do
  python tools/train.py --name base_s$s data=data/denpar_cls model=yolo26n-cls.pt epochs=30 imgsz=256 batch=32 optimizer=AdamW lr0=0.001 flipud=0.0 fliplr=0.5 seed=$s
  python scripts/eval_cls.py runs/base_s$s --data data/denpar_cls
  python tools/train.py --name wsd_s$s --schedule wsd --decay 0.2 data=data/denpar_cls model=yolo26n-cls.pt epochs=30 imgsz=256 batch=32 optimizer=AdamW lr0=0.001 flipud=0.0 fliplr=0.5 seed=$s
  python scripts/eval_cls.py runs/wsd_s$s --data data/denpar_cls
done

python tools/compare.py --a "runs/base_s*" --b "runs/wsd_s*" --metric macro_f1
python tools/compare.py --a "runs/base_s*" --b "runs/wsd_s*" --metric recall_severe
python scripts/plot_cls.py runs/base_s0 runs/base_s1 runs/base_s2 runs/wsd_s0 runs/wsd_s1 runs/wsd_s2 --bars --out runs/val_bars.png

# 4. Chọn ngưỡng trên val, đo test 1 lần, benchmark ONNX trên val, kiểm hồ sơ
python tools/calibrate.py runs/wsd_s0 --rule recall --target 0.85
python scripts/eval_cls.py runs/wsd_s0 --data data/denpar_cls --split test --final --reuse
python scripts/benchmark_onnx.py runs/wsd_s0 --data data/denpar_cls
python verify.py
```
