#!/usr/bin/env python
"""
Separates two different failures that raw Dice conflates:
  1. the model never found the tumour      (detection failure)
  2. the model found it but traced it badly (delineation quality)

and estimates how much of the small-tumour Dice gap is a property of the
Dice metric rather than of the model.
"""
import json, math
from pathlib import Path

from paths import SUMMARY as VAL

d = json.load(open(VAL))
rows = []
for c in d["metric_per_case"]:
    m = c["metrics"]["2"]
    if m["n_ref"] > 0 and not math.isnan(m["Dice"]):
        rows.append({
            "case": Path(c["reference_file"]).name.replace(".nii.gz", ""),
            "n_ref": int(m["n_ref"]),
            "n_pred": int(m.get("n_pred", 0)),
            "tp": int(m.get("TP", 0)),
            "fn": int(m.get("FN", 0)),
            "fp": int(m.get("FP", 0)),
            "dice": float(m["Dice"]),
        })
rows.sort(key=lambda r: r["n_ref"])
n = len(rows)


def dice_ceiling(vox):
    """Dice you would score on a sphere of this volume with a uniform
    1-voxel boundary error. Upper bound on achievable Dice at that
    boundary accuracy. Rough: assumes isotropic voxels and a sphere."""
    r = (3.0 * vox / (4.0 * math.pi)) ** (1.0 / 3.0)
    ratio = ((r + 1.0) / r) ** 3
    return 2.0 / (1.0 + ratio)


print("Tumour cases: %d\n" % n)

print("%-14s %5s %12s | %9s %9s | %9s %9s | %9s" %
      ("size quintile", "cases", "med voxels",
       "found", "any ovlp", "Dice all", "Dice found", "1vox ceil"))
print("-" * 96)

K = 5
for q in range(K):
    g = rows[q * n // K:(q + 1) * n // K]
    med = sorted(x["n_ref"] for x in g)[len(g) // 2]
    found = [x for x in g if x["tp"] > 0]
    overlap = [x for x in g if x["dice"] >= 0.10]
    dall = sum(x["dice"] for x in g) / len(g)
    dfound = sum(x["dice"] for x in found) / len(found) if found else float("nan")
    print("%-14s %5d %12d | %4d %4.0f%% %4d %4.0f%% | %9.3f %9.3f | %9.3f"
          % ("Q%d%s" % (q + 1, " smallest" if q == 0 else " largest" if q == K - 1 else ""),
             len(g), med,
             len(found), 100.0 * len(found) / len(g),
             len(overlap), 100.0 * len(overlap) / len(g),
             dall, dfound, dice_ceiling(med)))

print()
tot_found = sum(1 for x in rows if x["tp"] > 0)
print("Found at all (TP > 0):            %d / %d  (%.0f%%)" % (tot_found, n, 100.0 * tot_found / n))
miss = [x for x in rows if x["tp"] == 0]
print("Never found (TP = 0):             %d" % len(miss))
for x in miss:
    print("     %-13s %7d ref voxels, %7d predicted" % (x["case"], x["n_ref"], x["n_pred"]))

print()
q1 = rows[:n // K]
q5 = rows[4 * n // K:]
m1 = sorted(x["n_ref"] for x in q1)[len(q1) // 2]
m5 = sorted(x["n_ref"] for x in q5)[len(q5) // 2]
obs = (sum(x["dice"] for x in q5) / len(q5)) - (sum(x["dice"] for x in q1) / len(q1))
geo = dice_ceiling(m5) - dice_ceiling(m1)
print("Observed Q5 - Q1 Dice gap:        %.3f" % obs)
print("Gap from Dice's size bias alone:  %.3f   (same 1-voxel boundary error, both sizes)" % geo)
print("Remainder, genuinely the model:   %.3f   (%.0f%% of the gap)" % (obs - geo, 100.0 * (obs - geo) / obs))
print()
print("Caveat: the ceiling assumes a sphere and isotropic voxels, so it is an")
print("estimate of the metric's size bias, not an exact correction.")
