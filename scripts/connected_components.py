"""Are the far-away boundary errors disconnected false-positive blobs?"""
import csv, gc
from pathlib import Path
import numpy as np, nibabel as nib
from scipy import ndimage

from paths import VAL_DIR as VAL, OUT_DIR
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT = OUT_DIR / "connected_components.csv"
CLASSES = {1: "kidney", 2: "tumour"}


def class_mask(path, lab):
    """Read only the voxels of one class, as a cropped bool array."""
    prox = nib.load(str(path)).dataobj
    nz = prox.shape[0]
    keep = []
    for i in range(0, nz, 24):
        sl = (np.asarray(prox[i:i + 24]) == lab)
        keep.append(sl)
    m = np.concatenate(keep, axis=0)
    del keep
    if not m.any():
        return None
    idx = np.where(m)
    sl = tuple(slice(int(idx[d].min()), int(idx[d].max()) + 1) for d in range(3))
    out = np.ascontiguousarray(m[sl])
    del m, idx
    gc.collect()
    return out


cases = sorted(p.name.replace(".nii.gz", "") for p in VAL.glob("case_*.nii.gz"))
done = set()
if OUT.exists():
    done = {r["case"] for r in csv.DictReader(open(OUT, newline=""))}
todo = [c for c in cases if c not in done]

fh = open(OUT, "a", newline="")
w = csv.DictWriter(fh, fieldnames=["case", "class", "n_components", "largest_frac", "stray_voxels"])
if not done:
    w.writeheader()

for n, case in enumerate(todo, 1):
    for lab, name in CLASSES.items():
        m = class_mask(VAL / ("%s.nii.gz" % case), lab)
        if m is None:
            w.writerow({"case": case, "class": name, "n_components": 0,
                        "largest_frac": "", "stray_voxels": 0})
            continue
        lbl, k = ndimage.label(m)
        tot = int(m.sum())
        del m
        counts = np.bincount(lbl.ravel())
        del lbl
        gc.collect()
        big = int(counts[1:].max()) if k else 0
        w.writerow({"case": case, "class": name, "n_components": k,
                    "largest_frac": "%.4f" % (big / tot), "stray_voxels": tot - big})
        del counts
        gc.collect()
    fh.flush()
    print("[%d/%d] %s" % (n, len(todo), case), flush=True)
fh.close()

rows = list(csv.DictReader(open(OUT, newline="")))
print()
for name in CLASSES.values():
    sub = [r for r in rows if r["class"] == name and r["n_components"] not in ("", "0")]
    if not sub:
        continue
    k = [int(r["n_components"]) for r in sub]
    fr = [float(r["largest_frac"]) for r in sub]
    multi = sum(1 for x in k if x > 1)
    print("%-7s n=%d | mean comps %.1f | median %d | max %d | >1 comp in %d/%d (%.0f%%) | mean largest share %.3f"
          % (name, len(sub), sum(k) / len(k), sorted(k)[len(k) // 2], max(k),
             multi, len(sub), 100 * multi / len(sub), sum(fr) / len(fr)))
