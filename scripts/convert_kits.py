import json, os
from pathlib import Path

from paths import KITS23_DIR as SRC, NNUNET_RAW, DATASET
DST = NNUNET_RAW / DATASET

(DST / "imagesTr").mkdir(parents=True, exist_ok=True)
(DST / "labelsTr").mkdir(parents=True, exist_ok=True)

cases = []
for c in sorted(SRC.glob("case_*")):
    img, seg = c / "imaging.nii.gz", c / "segmentation.nii.gz"
    if not (img.exists() and seg.exists()):
        continue
    dst_img = DST / "imagesTr" / f"{c.name}_0000.nii.gz"
    dst_seg = DST / "labelsTr" / f"{c.name}.nii.gz"
    if not dst_img.exists():
        os.link(img, dst_img)
    if not dst_seg.exists():
        os.link(seg, dst_seg)
    cases.append(c.name)
    print("linked", c.name)

json.dump({
    "channel_names": {"0": "CT"},
    "labels": {"background": 0, "kidney": 1, "tumor": 2, "cyst": 3},
    "numTraining": len(cases),
    "file_ending": ".nii.gz",
}, open(DST / "dataset.json", "w"), indent=2)

print("\n%d cases linked to %s" % (len(cases), DST))