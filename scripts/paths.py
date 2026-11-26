"""
Where the data and results live. Every script imports its paths from here.

nnU-Net already requires nnUNet_raw, nnUNet_preprocessed and nnUNet_results
to be set, so these scripts reuse them. If they are not set, the author's
layout (D:\\fenster\\nnunet\\...) is used.

Optional overrides:
    KITS23_DIR    the downloaded KiTS23 'dataset' folder (convert_kits.py, kidney_viewer.py)
    KITS_TRAINER  default nnUNetTrainer_100epochs
    KITS_PLANS    default nnUNetResEncUNetPlans_8G
    KITS_CONFIG   default 3d_fullres
    KITS_FOLD     default 0
"""
import os
from pathlib import Path


def _env(name, default):
    v = os.environ.get(name)
    return Path(v) if v else Path(default)


_FALLBACK = Path(r"D:\fenster")

NNUNET_RAW = _env("nnUNet_raw", _FALLBACK / "nnunet" / "raw")
NNUNET_PRE = _env("nnUNet_preprocessed", _FALLBACK / "nnunet" / "preprocessed")
NNUNET_RES = _env("nnUNet_results", _FALLBACK / "nnunet" / "results")
KITS23_DIR = _env("KITS23_DIR", _FALLBACK / "kits23" / "dataset")

DATASET = "Dataset220_KiTS2023"
TRAINER = os.environ.get("KITS_TRAINER", "nnUNetTrainer_100epochs")
PLANS = os.environ.get("KITS_PLANS", "nnUNetResEncUNetPlans_8G")
CONFIG = os.environ.get("KITS_CONFIG", "3d_fullres")
FOLD = os.environ.get("KITS_FOLD", "0")

IMG_DIR = NNUNET_RAW / DATASET / "imagesTr"
GT_DIR = NNUNET_PRE / DATASET / "gt_segmentations"
RUN_DIR = NNUNET_RES / DATASET / f"{TRAINER}__{PLANS}__{CONFIG}" / f"fold_{FOLD}"
VAL_DIR = RUN_DIR / "validation"
SUMMARY = VAL_DIR / "summary.json"

OUT_DIR = Path(__file__).resolve().parent.parent / "results"
FIG_DIR = OUT_DIR / "figures"
