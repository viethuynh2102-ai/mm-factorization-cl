# Phân tích kết quả thí nghiệm (cập nhật liên tục)

File này được cập nhật mỗi khi trên Drive (`MyDrive/mmfcl/outputs/<exp>/<run>/results.json`) có thêm run đã chạy xong.
Mọi con số đều đọc trực tiếp từ `results.json`. Nhận định nào chưa đủ seed sẽ được ghi rõ là **sơ bộ**.

## Trạng thái

| Phase | Exp | Số run xong | Trạng thái |
|---|---|---|---|
| Dữ liệu | `data/` | 6/6 bộ | **Xong lúc 23:31**: cifar10, cifar100, flickr30k, coco_val2017, aro, sugarcrepe (chưa bật coco_karpathy, mmimdb) |
| 0 | `phase0_simclr_cifar` | 0 | **đang chạy** run `seed=0` (bắt đầu 23:31, 200 epoch, dự kiến 2–2,5 giờ trên T4) |
| 1a | `phase1_synthetic` | 0 | chưa có kết quả |
| 1b | `phase1_trifeature` | 0 | chưa có kết quả |
| 1c | `mi_check` | 0 | chưa có kết quả |
| 2 | `phase2_flickr30k` | 0 | chưa có kết quả |
| 2b | `phase2_coco` | 0 | chưa có kết quả |
| 4 | `phase4_mmimdb` | 0 | chưa có kết quả |

## Phase 0: SimCLR trên CIFAR-10 (L1, L2, L4)

_Đang chạy `seed=0` (run chuẩn, B=512, τ=0.2, 200 epoch)._

Mốc tham chiếu khi đọc kết quả: SimCLR với ResNet-18 trên CIFAR-10 sau 200 epoch thường đạt khoảng 80–85% kNN và 85–88% linear (các bản tái lập công khai; paper gốc báo cáo khoảng 94% với ResNet-50 sau 1000 epoch). Nếu kết quả thấp hơn nhiều so với mốc này thì là dấu hiệu có lỗi trong pipeline (augmentation, LR scaling, BN).

## Phase 1a: Synthetic có ground truth (G1, L5)

_Chưa có kết quả._

## Phase 1b: Bimodal Trifeature, R / U / S (G1, G2, L3, L4, L10)

_Chưa có kết quả._

## Phase 1c: ước lượng MI (L8)

_Chưa có kết quả._

## Phase 2: Flickr30k (G1–G4, L1, L2, L6, L12)

_Chưa có kết quả._

## Phase 2b: COCO Karpathy

_Chưa có kết quả._

## Phase 4: MM-IMDb, synergy

_Chưa có kết quả._

## Tổng hợp theo giả thuyết

| Giả thuyết | Bằng chứng hiện có | Kết luận |
|---|---|---|
| G1: Cross+Self và FactorCL cải thiện "cái riêng"; synergy chỉ có khi fuse | — | chưa đủ dữ liệu |
| G2: bỏ crop ở nhánh cross, giữ crop ở nhánh self | — | chưa đủ dữ liệu |
| G3: text augmentation thay đổi "cái chung" | — | chưa đủ dữ liệu |
| G4: factorization ≠ compositionality | — | chưa đủ dữ liệu |
| G5: FactorCLIP giữ zero-shot của CLIP và linear probe của SLIP | — | chưa đủ dữ liệu |

## Nhật ký cập nhật

- 2026-11-27 22:4x: tạo file. Trên Drive mới có `data/raw/cifar10` (đang tải), `outputs/` còn trống.
- 2026-11-27 23:12: CIFAR-10 xong (`prepared/cifar10`: train_x 153,6 MB, test_x 30,7 MB, classes.json). Tải từ cs.toronto.edu chậm (~95 KB/s, khoảng 30 phút cho 170 MB), nên CIFAR-100 sẽ mất thời gian tương tự. Chưa có run nào trong `outputs/`.
- 2026-11-27 23:47: dữ liệu đã chuẩn bị xong toàn bộ, kích thước cache khớp kỳ vọng:
    - Flickr30k: 31.014 ảnh = Karpathy 29k/1.014/1k; `images_144.npy` 1,93 GB; zip 4,39 GB tải trong khoảng 6 phút.
    - COCO val2017: 5.000 ảnh.
    - ARO: 5.000 item mỗi subset (VG-R, VG-A).
    - SugarCrepe: 7 file json.
    - CIFAR-100 cũng tải mất khoảng 20 phút (máy chủ toronto chậm).

  Phase 0 `seed=0` bắt đầu lúc 23:31.
