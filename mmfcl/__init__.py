"""mmfcl: shared / unique / synergy factorization experiments for (multimodal) contrastive learning.

Package layout
--------------
utils/      config loading, seeding, paths (Drive vs local)
data/       download (gdown) + prepare caches + torch datasets + tokenizer
augment/    batched GPU image augmentation, vector and text augmentation
models/     encoders (ResNet, small ConvNet, MLP, text Transformer), heads, fusion
losses/     NT-Xent / CLIP InfoNCE, MI critics (InfoNCE lower / NCE-CLUB upper), HSIC/CKA, Barlow
methods/    simclr, clip, slip, factorcl, decur, comm, factorclip (G5)
train/      generic trainer (AMP, cosine LR, resumable checkpoints)
eval/       linear probe, kNN, zero-shot, retrieval, ARO/SugarCrepe, R/U/S probes, geometry
experiments/ MI-estimator check, result aggregation
run.py      single run entry point;  sweep.py  grid runner
"""

__version__ = "0.1.0"
