#!/usr/bin/env python
"""
Full segmentation metric set for the fold 0 validation predictions.

Adds to Dice/IoU the boundary metrics KiTS23 and most segmentation papers
report: 95th-percentile Hausdorff, average symmetric surface distance, and
normalized surface Dice at 1 mm and 2 mm tolerance.

    python full_metrics.py

Writes results/full_metrics.csv and prints a per-class summary.
Volumes are cropped to the region of interest before any distance transform,
so peak memory stays a few hundred MB.
"""
import csv, math
from pathlib import Path

import numpy as np
import nibabel as nib
from scipy import ndimage

from paths import GT_DIR, VAL_DIR, OUT_DIR
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT = OUT_DIR / "full_metrics.csv"

CLASSES = {1: "kidney", 2: "tumour", 3: "cyst"}
TOLS = (1.0, 2.0)          # mm, for normalized surface Dice
PAD = 12                   # voxels of margin around the ROI


def load(path):
    img = nib.load(str(path))
    prox = img.dataobj
    out = np.empty(prox.shape, dtype=np.uint8)
    for i in range(0, prox.shape[0], 32):
        out[i:i + 32] = np.asarray(prox[i:i + 32]).astype(np.uint8, copy=False)
    sp = img.header.get_zooms()[:3]
    return out, tuple(float(s) for s in sp)


def crop(a, b, pad=PAD):
    """Shrink both arrays to the padded bounding box of their union."""
    m = (a | b)
    if not m.any():
        return a, b
    idx = np.where(m)
    sl = []
    for d in range(3):
        lo = max(int(idx[d].min()) - pad, 0)
        hi = min(int(idx[d].max()) + pad + 1, m.shape[d])
        sl.append(slice(lo, hi))
    sl = tuple(sl)
    return a[sl], b[sl]


def surface(mask):
    """Boundary voxels of a binary mask."""
    if not mask.any():
        return mask
    er = ndimage.binary_erosion(mask, iterations=1, border_value=0)
    return mask & ~er


def boundary_stats(gt, pr, spacing):
    """Returns hd95, assd, and nsd at each tolerance. NaN if either is empty."""
    nan = float("nan")
    if not gt.any() or not pr.any():
        return nan, nan, [nan] * len(TOLS)

    gs, ps = surface(gt), surface(pr)
    if not gs.any() or not ps.any():
        return nan, nan, [nan] * len(TOLS)

    # distance to the nearest surface voxel of the other mask
    dt_to_p = ndimage.distance_transform_edt(~ps, sampling=spacing)
    dt_to_g = ndimage.distance_transform_edt(~gs, sampling=spacing)

    d_gp = dt_to_p[gs]     # gt surface -> pred surface
    d_pg = dt_to_g[ps]     # pred surface -> gt surface

    hd95 = float(max(np.percentile(d_gp, 95), np.percentile(d_pg, 95)))
    assd = float((d_gp.sum() + d_pg.sum()) / (d_gp.size + d_pg.size))

    nsd = []
    for t in TOLS:
        hit = int((d_gp <= t).sum() + (d_pg <= t).sum())
        nsd.append(hit / float(d_gp.size + d_pg.size))
    return hd95, assd, nsd


def dice_iou(gt, pr):
    inter = int(np.logical_and(gt, pr).sum())
    s = int(gt.sum()) + int(pr.sum())
    union = int(np.logical_or(gt, pr).sum())
    d = float("nan") if s == 0 else 2.0 * inter / s
    i = float("nan") if union == 0 else inter / float(union)
    return d, i


cases = sorted(p.name.replace(".nii.gz", "") for p in VAL_DIR.glob("case_*.nii.gz"))
if not cases:
    raise SystemExit("no predictions found in %s" % VAL_DIR)

FIELDS = ["case", "class", "n_ref", "n_pred", "dice", "iou",
          "hd95_mm", "assd_mm", "nsd_1mm", "nsd_2mm", "spacing_mm"]

rows = []
done = set()
if OUT.exists():
    with open(OUT, newline="") as f:
        for r in csv.DictReader(f):
            rows.append(r)
            done.add(r["case"])
    for r in rows:
        for k in ("n_ref", "n_pred"):
            r[k] = int(r[k])
        for k in ("dice", "iou", "hd95_mm", "assd_mm", "nsd_1mm", "nsd_2mm"):
            r[k] = float(r[k])

todo = [c for c in cases if c not in done]
print("%d cases total, %d already done, %d to go\n" % (len(cases), len(done), len(todo)))

fh = open(OUT, "a", newline="")
writer = csv.DictWriter(fh, fieldnames=FIELDS)
if not done:
    writer.writeheader()

for n, case in enumerate(todo, 1):
    gt_v, sp = load(GT_DIR / ("%s.nii.gz" % case))
    pr_v, _ = load(VAL_DIR / ("%s.nii.gz" % case))
    if gt_v.shape != pr_v.shape:
        print("  %-13s SHAPE MISMATCH, skipped" % case)
        continue
    for lab, name in CLASSES.items():
        g = gt_v == lab
        p = pr_v == lab
        n_ref, n_pred = int(g.sum()), int(p.sum())
        d, i = dice_iou(g, p)
        gc, pc = crop(g, p)
        hd95, assd, nsd = boundary_stats(gc, pc, sp)
        row = {
            "case": case, "class": name, "n_ref": n_ref, "n_pred": n_pred,
            "dice": d, "iou": i, "hd95_mm": hd95, "assd_mm": assd,
            "nsd_1mm": nsd[0], "nsd_2mm": nsd[1],
            "spacing_mm": "%.2f x %.2f x %.2f" % sp,
        }
        rows.append(row)
        writer.writerow(row)
    fh.flush()
    print("  [%3d/%d] %s" % (n, len(todo), case), flush=True)

fh.close()
print("\nwrote %s\n" % OUT)


def agg(vals):
    v = [x for x in vals if not math.isnan(x)]
    return (sum(v) / len(v), len(v)) if v else (float("nan"), 0)

print("%-8s %6s | %7s %7s %9s %9s %8s %8s" %
      ("class", "cases", "Dice", "IoU", "HD95 mm", "ASSD mm", "NSD 1mm", "NSD 2mm"))
print("-" * 76)
for name in CLASSES.values():
    sub = [r for r in rows if r["class"] == name and r["n_ref"] > 0]
    d, nd = agg([r["dice"] for r in sub])
    i, _ = agg([r["iou"] for r in sub])
    h, nh = agg([r["hd95_mm"] for r in sub])
    a, _ = agg([r["assd_mm"] for r in sub])
    n1, _ = agg([r["nsd_1mm"] for r in sub])
    n2, _ = agg([r["nsd_2mm"] for r in sub])
    print("%-8s %6d | %7.4f %7.4f %9.2f %9.2f %8.4f %8.4f" % (name, nd, d, i, h, a, n1, n2))
print("\nAveraged over cases where the class is present in the ground truth.")
print("HD95 and ASSD are in millimetres, using each case's own voxel spacing.")
