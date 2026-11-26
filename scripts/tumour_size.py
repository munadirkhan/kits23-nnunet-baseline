import json, math
from pathlib import Path

from paths import SUMMARY as VAL

d = json.load(open(VAL))
rows = []
for c in d["metric_per_case"]:
    m = c["metrics"]["2"]
    if m["n_ref"] > 0 and not math.isnan(m["Dice"]):
        name = Path(c["reference_file"]).name.replace(".nii.gz", "")
        rows.append((name, int(m["n_ref"]), float(m["Dice"])))
rows.sort(key=lambda r: r[1])
n = len(rows)


def rank(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def spearman(xs, ys):
    rx, ry = rank(xs), rank(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else float("nan")


rho = spearman([r[1] for r in rows], [r[2] for r in rows])
print("Does tumour size predict segmentation quality?  (%d cases)" % n)
print("  Spearman rank correlation, tumour voxels vs Dice:  %+.3f" % rho)
print()

K = 5
print("  %-18s %6s %13s %12s %10s" % ("size quintile", "cases", "median voxels", "mean Dice", "frac <0.30"))
for q in range(K):
    grp = rows[q * n // K:(q + 1) * n // K]
    vox = [g[1] for g in grp]
    dc = [g[2] for g in grp]
    bad = sum(1 for v in dc if v < 0.30) / len(dc)
    print("  %-18s %6d %13d %12.3f %9.0f%%"
          % ("Q%d %s" % (q + 1, "(smallest)" if q == 0 else "(largest)" if q == K - 1 else ""),
             len(grp), sorted(vox)[len(vox) // 2], sum(dc) / len(dc), 100 * bad))

print()
print("  5 smallest tumours:")
for name, vox, dc in rows[:5]:
    print("    %-13s %9d voxels   Dice %.3f" % (name, vox, dc))
print("  5 largest tumours:")
for name, vox, dc in rows[-5:]:
    print("    %-13s %9d voxels   Dice %.3f" % (name, vox, dc))
