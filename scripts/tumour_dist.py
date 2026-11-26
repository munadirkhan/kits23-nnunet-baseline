import json, math
from pathlib import Path

from paths import SUMMARY as VAL

d = json.load(open(VAL))
vals = sorted(c["metrics"]["2"]["Dice"] for c in d["metric_per_case"]
              if c["metrics"]["2"]["n_ref"] > 0 and not math.isnan(c["metrics"]["2"]["Dice"]))
n = len(vals)

print("Tumour Dice over %d validation cases containing a tumour" % n)
print("  mean    %.4f" % (sum(vals) / n))
print("  median  %.4f" % vals[n // 2])
print("  25th    %.4f" % vals[n // 4])
print("  75th    %.4f" % vals[3 * n // 4])
print()

buckets = [(0.00, 0.01, "complete miss  (<0.01)"),
           (0.01, 0.30, "severe failure (0.01-0.30)"),
           (0.30, 0.60, "poor           (0.30-0.60)"),
           (0.60, 0.80, "usable         (0.60-0.80)"),
           (0.80, 1.01, "good           (>=0.80)")]
for lo, hi, name in buckets:
    k = sum(1 for v in vals if lo <= v < hi)
    bar = "#" * int(round(40 * k / n))
    print("  %-28s %3d  %5.1f%%  %s" % (name, k, 100 * k / n, bar))

excl = [v for v in vals if v >= 0.01]
print()
print("mean excluding complete misses: %.4f over %d cases" % (sum(excl) / len(excl), len(excl)))
print("the %d complete misses cost %.4f of the reported mean"
      % (n - len(excl), sum(excl) / len(excl) - sum(vals) / n))
