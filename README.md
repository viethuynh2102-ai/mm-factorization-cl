# mm-factorization-cl

Pipeline thí nghiệm cho ghi chú nghiên cứu *"Factorization cái chung – cái riêng trong Contrastive Learning ảnh–văn bản"*, đi từ baseline SimCLR qua CLIP, SLIP, FactorCL, DeCUR, CoMM đến đề xuất **FactorCLIP (G5)**. Code viết bằng PyTorch, chạy trên Google Colab và lưu dữ liệu cùng kết quả trên Google Drive.

**Bắt đầu tại:** [notebooks/colab_experiments.ipynb](notebooks/colab_experiments.ipynb). Mở notebook trong Colab rồi chạy lần lượt từng cell.

## Cấu trúc module

```
mmfcl/
  utils/        config YAML (_base_ + override dạng key.sub=value), seed, đường dẫn Drive/local
  data/
    registry.py   danh sách dataset đã chọn và nguồn tải (URL / Google-Drive ID)
    download.py   fetch() qua gdown (fallback huggingface_hub/urllib), md5, extract
    prepare.py    CLI: tải + chuyển thành cache .npy uint8 trên Drive
    synthetic.py  dữ liệu FactorCL-style với latent shared / irr / u1 / u2 có ground truth
    trifeature.py Bimodal Trifeature (shape=R, texture=U, texture1×color2=S, shortcut bits)
    datasets.py   CIFAR, Flickr30k/COCO, ARO, SugarCrepe
    tokenizer.py  word-level (mặc định) hoặc BERT WordPiece
    collate.py    gom batch, tokenize, MixGen
  augment/
    gpu.py        augmentation ảnh SimCLR chạy theo batch trên GPU (crop/flip/jitter/gray/blur)
    text.py       EDA, multi-caption, LLM rewrite, hard negative theo luật (NegCLIP-style)
    __init__.py   preset + Augmenter: view theo modality × branch (cross/self/unique/fused)
  models/       ResNet, ConvNet, MLP, text Transformer, projection head, fusion Transformer/linear
  losses/       NT-Xent, CLIP InfoNCE (+hard neg), critic InfoNCE/NCE-CLUB, HSIC/CKA, Barlow
  methods/      simclr | clip | slip | factorcl | decur | comm | factorclip
  train/        Trainer (AMP, cosine + warmup, checkpoint/resume), AdamW/SGD/LARS
  eval/         kNN, linear probe, zero-shot, retrieval, ARO/SugarCrepe (+blind), probe R/U/S,
                ridge R² trên latent, modality gap, alignment/uniformity, effective rank, CKA/HSIC
  experiments/  mi_check (L8), aggregate (mean ± std theo seed)
  run.py        một run;  sweep.py  quét lưới (mỗi run một subprocess, bỏ qua run đã xong)
configs/        base, cifar_simclr (Phase 0), synthetic, trifeature (Phase 1), flickr30k (Phase 2)
tests/          smoke test end-to-end trên CPU với dữ liệu giả
```

## Ánh xạ thí nghiệm sang giả thuyết

| Phase | Lệnh | Kiểm chứng |
|---|---|---|
| 0 SimCLR CIFAR-10 | `sweep --config configs/cifar_simclr.yaml --grid method.tau=... / trainer.batch_size=...` | L1, L2, L4 |
| 1a Synthetic | `--grid method.name=... data.synthetic.label=redundant,balanced,unique` | G1, L5 (R² trên từng latent) |
| 1b Trifeature | `--grid method.name=...`, `augment.m1.*`, `data.trifeature.shortcut_bits`, `method.fusion.name`, `method.common_ratio`, `method.shared_ratio`, `method.independence` | G1 (R/U/S), G2, L3, L4, L10 |
| 1c MI check | `python -m mmfcl.experiments.mi_check` | L8 |
| 2 Flickr30k | `--grid method.name=... augment.m1.cross=light,simclr data.text.cross=none,eda,multi_caption data.text.hard_negatives=false,true` | G1–G4, L1, L2, L6, L12 |

## Dữ liệu

Các bộ được chọn để vừa Colab và Drive free 15 GB. Tất cả tải bằng `gdown` vào `MyDrive/mmfcl/data/raw/`:

| Dataset | Dùng cho | Nguồn |
|---|---|---|
| cifar10 / cifar100 | Phase 0; zero-shot + linear probe | cs.toronto.edu (có kiểm md5) |
| flickr30k | pretrain image-text, retrieval 1k (Karpathy split) | HF `nlphuji/flickr30k` |
| coco_val2017 | retrieval 5k, ảnh của SugarCrepe | images.cocodataset.org |
| aro | VG-Relation / VG-Attribution | Google-Drive ID từ repo ARO chính thức |
| sugarcrepe | 7 subset hard negative | GitHub RAIVNLab/sugar-crepe |

Synthetic và Trifeature được sinh bằng code. Không đưa vào: CC3M/12M, DataComp, MM-IMDb, Winoground (quá lớn hoặc gated). Lưu ý: COCO 5k ở đây là **val2017**, không phải Karpathy test 5k.

```bash
python -m mmfcl.data.prepare --datasets cifar10 cifar100 flickr30k coco_val2017 aro sugarcrepe
```

## Chạy

```bash
python -m mmfcl.run   --config configs/trifeature.yaml method.name=comm seed=0
python -m mmfcl.sweep --config configs/trifeature.yaml --grid method.name=clip,slip,comm seed=0,1,2
python -m mmfcl.experiments.aggregate --exp phase1_trifeature --metrics "backbone/*" "fused/*"
python tests/test_smoke.py      # khoảng 3–5 phút trên CPU, dữ liệu giả
```

Mỗi run ghi `config.yaml`, `history.jsonl`, `last.pt` và `results.json` (cùng phổ trị riêng `spectrum_*.npy`) vào `MyDrive/mmfcl/outputs/<exp>/<run>/`. Run đã có `results.json` sẽ được bỏ qua. Run bị ngắt sẽ resume từ `last.pt`.

## Ghi chú cài đặt

- **FactorCL** dùng critic tách được g(a)ᵀh(b)/τ. Critic của NCE-CLUB học bằng InfoNCE trên input đã detach, còn encoder nhận gradient qua bản sao critic đã detach tham số.
- **CoMM** dùng thêm hai số hạng unimodal đối chiếu chéo view (Z_i^a với Z″, Z_i^b với Z′) để không số hạng nào bị giải tầm thường.
- **FactorCLIP (G5)** dùng gate g ∈ [0,1]^D chung cho hai modality: shared = g⊙z đi vào CLIP InfoNCE; toàn bộ z đi vào SimCLR nội modality; HSIC(g⊙z, (1−g)⊙z) (hoặc NCE-CLUB) làm penalty độc lập. Gate có hai chế độ: `fixed` (tỉ lệ cố định, giống DeCUR) và `learned` (tỉ lệ thích nghi, được log thành `final/shared_ratio`).
- **Blind baseline** cho ARO/SugarCrepe: chấm điểm caption bằng embedding ảnh trung bình, tức không nhìn ảnh cụ thể (xem SugarCrepe).
- "SimCLR" trong repo này là SimCLR nội modality (Self). Nó khác "SimCLR" trong bài FactorCL, vốn là CL cross-modal.
