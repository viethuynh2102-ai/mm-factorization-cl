# Phân tích kết quả thí nghiệm (cập nhật liên tục)

File này được cập nhật mỗi khi trên Drive (`MyDrive/mmfcl/outputs/<exp>/<run>/results.json`) có thêm run đã chạy xong.
Mọi con số đều đọc trực tiếp từ `results.json`. Nhận định nào chưa đủ seed sẽ được ghi rõ là **sơ bộ**.

## Trạng thái

| Phase | Exp | Số run xong | Trạng thái |
|---|---|---|---|
| Dữ liệu | `data/` | 6/6 bộ | **Xong lúc 23:31**: cifar10, cifar100, flickr30k, coco_val2017, aro, sugarcrepe (chưa bật coco_karpathy, mmimdb) |
| 0 | `phase0_simclr_cifar` | 0 | ⚠️ run `seed=0` chạy **~8 phút/epoch** (kỳ vọng ~40 s); đã sửa code, **cần dừng và chạy lại** |
| 1a | `phase1_synthetic` | 0 | chưa có kết quả |
| 1b | `phase1_trifeature` | 0 | chưa có kết quả |
| 1c | `mi_check` | 0 | chưa có kết quả |
| 2 | `phase2_flickr30k` | 0 | chưa có kết quả |
| 2b | `phase2_coco` | 0 | chưa có kết quả |
| 4 | `phase4_mmimdb` | 0 | chưa có kết quả |

## Phase 0: SimCLR trên CIFAR-10 (L1, L2, L4)

_Run `seed=0` (B=512, τ=0.2, 200 epoch) chạy quá chậm, cần chạy lại sau khi `git pull`._

**Theo dõi trong lúc train (run cũ, chậm).** Mỗi 25 epoch chạy kNN (k=200) trên CIFAR-10 test:

| Epoch | Loss NT-Xent | kNN CIFAR-10 (%) |
|---|---|---|
| 1 | 5,97 | — |
| 25 | 3,54 | **71,45** |
| 27 | 3,53 | — |

Nhận định (**sơ bộ**, 1 seed, giữa chừng): 71,5% kNN sau 25/200 epoch là bình thường với SimCLR ResNet-18 trên CIFAR-10. Các bản tái lập công khai thường đạt khoảng 65–75% ở mốc này và 80–85% khi xong 200 epoch. Vậy pipeline học đúng (augmentation, loss, LR scaling); vấn đề duy nhất là tốc độ. Loss đã gần phẳng (3,54 → 3,53 trong 2 epoch) vì LR vẫn còn cao; loss sẽ giảm tiếp theo lịch cosine.

**Bất thường về tốc độ.** `history.jsonl` cho thấy epoch 1 kết thúc lúc 16:39 UTC và epoch 2 lúc 16:47 UTC, tức khoảng 8 phút/epoch. Với 200 epoch, run sẽ mất khoảng 27 giờ, chậm hơn kỳ vọng khoảng 12 lần. Loss vẫn giảm bình thường (5,97 → 5,06; log(2·512−1) ≈ 6,93), nên đây là vấn đề tốc độ chứ không phải lỗi học.

Nguyên nhân có khả năng nhất (đã sửa ở commit `fix: …`):
1. **AMP chọn bf16 trên T4.** `torch.cuda.is_bf16_supported()` trả về True trên T4 nhờ *emulation*, nên autocast chạy bf16 giả lập, chậm hơn fp16 nhiều lần. Code giờ chỉ dùng bf16 khi GPU có compute capability ≥ 8 (A100/L4), còn lại dùng fp16 + GradScaler.
2. **CIFAR đọc mmap trực tiếp từ Drive**, nên mỗi batch là hàng trăm lần đọc ngẫu nhiên qua FUSE. Code giờ copy file về local trước, giống các bộ khác.

Ngoài ra, mỗi epoch giờ ghi thêm `epoch_sec` và `samples_per_sec` vào `history.jsonl`, và dòng `[trainer] device=… amp=…` được in lúc bắt đầu, để kiểm tra nhanh.
Lưu ý: lỗi bf16 ảnh hưởng **mọi phase** chạy trên T4, nên các run khác (nếu đã bắt đầu) cũng nên chạy lại.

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
- 2026-11-28 00:10: phát hiện Phase 0 chạy ~8 phút/epoch (2 epoch trong 16 phút). Đã sửa AMP (bf16 bị emulate trên T4 → chuyển sang fp16) và chuyển CIFAR sang đọc từ bản copy local; đã chạy lại smoke test và qua. Cần: dừng cell Phase 0, chạy lại cell setup (`git pull`), rồi chạy lại Phase 0. Run cũ chưa có `last.pt`, nên sẽ bắt đầu lại từ đầu; `history.jsonl` cũ được tự động xoá. _(Đã lỗi thời, xem dòng 00:30.)_
- 2026-11-28 00:30: run cũ vẫn chạy chậm (epoch 3→5 mất 24 phút) và đã lưu `last.pt` ở epoch 5 (00:11). Khi chạy lại bằng code mới, run sẽ **resume từ epoch 5**. Đã sửa lỗi resume: checkpoint lưu lúc GradScaler tắt (bf16) có state rỗng, load vào scaler fp16 sẽ lỗi; giờ bỏ qua state rỗng. Đã test resume và chạy được. **Push lên GitHub vẫn chờ bạn đăng nhập lại** (3 commit đang nằm ở máy).
- 2026-11-28 03:10: Phase 0 (run cũ) đã tới epoch 27; lần monitor đầu tiên cho **kNN CIFAR-10 = 71,45% ở epoch 25**, khớp với mức kỳ vọng nên pipeline học đúng. Vẫn chạy khoảng 8 phút/epoch. Push vẫn chờ đăng nhập GitHub (đang có 4 commit ở máy).
