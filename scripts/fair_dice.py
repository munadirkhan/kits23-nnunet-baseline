import json, math
from paths import SUMMARY
p = str(SUMMARY)
d = json.load(open(p))
names = {"1": "kidney", "2": "tumor", "3": "cyst"}
for k in ["1", "2", "3"]:
    vals = [c["metrics"][k]["Dice"] for c in d["metric_per_case"]
            if c["metrics"][k]["n_ref"] > 0 and not math.isnan(c["metrics"][k]["Dice"])]
    print("%-7s present in %3d/98 cases, mean Dice %.4f" % (names[k], len(vals), sum(vals)/len(vals)))
