"""Datasets selected for the experiment plan (see README, section "Data").

Only datasets that fit a Colab + Google Drive (15 GB free) budget are included:

  name          used for                                         size on Drive
  ------------  -----------------------------------------------  -------------
  cifar10       Phase 0 SimCLR; zero-shot + linear probe          ~170 MB raw
  cifar100      zero-shot + linear probe                          ~170 MB raw
  flickr30k     Phase 2 image-text pretraining + 1k retrieval     4.4 GB raw (+~2 GB cache)
  coco_val2017  COCO 5k retrieval (val2017) + SugarCrepe images   ~1 GB raw
  aro           VG-Relation / VG-Attribution (compositionality)   ~1 GB raw
  sugarcrepe    7 hard-negative subsets (json, images = COCO)     <5 MB
  coco_karpathy Phase 2 pretraining on COCO 2014, Karpathy split    ~20 GB raw (+~8 GB cache)
                (113k train / 5k val / 5k test) + standard 5k retrieval
  mmimdb        Phase 4 synergy: poster + plot, 23-genre multilabel  8.7 GB raw (+~1.6 GB cache)

Synthetic Gaussian (FactorCL-style) and Bimodal Trifeature are generated in code:
no download.
"""

DATASETS = {
    "cifar10": {
        "files": [{
            "name": "cifar-10-python.tar.gz",
            "sources": ["https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"],
            "md5": "c58f30108f718f92721af3b95e74349a",
        }],
    },
    "cifar100": {
        "files": [{
            "name": "cifar-100-python.tar.gz",
            "sources": ["https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz"],
            "md5": "eb9058c3a382ffc7106e4002c42a8d85",
        }],
    },
    "flickr30k": {
        # Karpathy split annotations (columns: raw, sentids, split, filename, img_id)
        "files": [
            {"name": "flickr_annotations_30k.csv",
             "sources": ["https://huggingface.co/datasets/nlphuji/flickr30k/resolve/main/flickr_annotations_30k.csv",
                         "hf://nlphuji/flickr30k/flickr_annotations_30k.csv"]},
            {"name": "flickr30k-images.zip",
             "sources": ["https://huggingface.co/datasets/nlphuji/flickr30k/resolve/main/flickr30k-images.zip",
                         "hf://nlphuji/flickr30k/flickr30k-images.zip"]},
        ],
    },
    "coco_val2017": {
        "files": [
            {"name": "annotations_trainval2017.zip",
             "sources": ["http://images.cocodataset.org/annotations/annotations_trainval2017.zip"]},
            {"name": "val2017.zip",
             "sources": ["http://images.cocodataset.org/zips/val2017.zip"]},
        ],
    },
    "aro": {
        # Google-Drive ids taken from mertyg/vision-language-models-are-bows (dataset_zoo/aro_datasets.py)
        "files": [
            {"name": "visual_genome_relation.json", "sources": ["1kX2iCHEv0CADL8dSO1nMdW-V0NqIAiP3"]},
            {"name": "visual_genome_attribution.json", "sources": ["13tWvOrNOLHxl3Rm9cR3geAdHx2qR3-Tw"]},
            {"name": "vgr_vga_images.zip", "sources": ["1qaPlrwhGNMrR3a11iopZUT_GPP_LrgP9"]},
        ],
    },
    "coco_karpathy": {
        # Karpathy split as distributed by BLIP (Salesforce); the train json has one entry per caption
        "files": [
            {"name": "coco_karpathy_train.json",
             "sources": ["https://storage.googleapis.com/sfr-vision-language-research/datasets/coco_karpathy_train.json"]},
            {"name": "coco_karpathy_val.json",
             "sources": ["https://storage.googleapis.com/sfr-vision-language-research/datasets/coco_karpathy_val.json"]},
            {"name": "coco_karpathy_test.json",
             "sources": ["https://storage.googleapis.com/sfr-vision-language-research/datasets/coco_karpathy_test.json"]},
            {"name": "train2014.zip", "sources": ["http://images.cocodataset.org/zips/train2014.zip"]},
            {"name": "val2014.zip", "sources": ["http://images.cocodataset.org/zips/val2014.zip"]},
        ],
    },
    "mmimdb": {
        "files": [{"name": "mmimdb.tar.gz", "sources": ["https://archive.org/download/mmimdb/mmimdb.tar.gz"]}],
    },
    "sugarcrepe": {
        "files": [
            {"name": f"{s}.json",
             "sources": [f"https://raw.githubusercontent.com/RAIVNLab/sugar-crepe/main/data/{s}.json"]}
            for s in ["add_att", "add_obj", "replace_att", "replace_obj", "replace_rel", "swap_att", "swap_obj"]
        ],
        "requires": ["coco_val2017"],
    },
}

SUGARCREPE_SUBSETS = ["add_att", "add_obj", "replace_att", "replace_obj", "replace_rel", "swap_att", "swap_obj"]

# the 23 genres used by Arevalo et al. (2017) / CoMM for MM-IMDb
MMIMDB_GENRES = ["Drama", "Comedy", "Romance", "Thriller", "Crime", "Action", "Adventure", "Horror", "Documentary",
                 "Mystery", "Sci-Fi", "Fantasy", "Family", "Biography", "War", "History", "Music", "Animation",
                 "Musical", "Western", "Sport", "Short", "Film-Noir"]
