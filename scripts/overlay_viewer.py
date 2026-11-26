#!/usr/bin/env python
"""
overlay_viewer.py - qualitative comparison of nnU-Net predictions against
                    ground truth on KiTS23 fold-0 validation cases.

Produces, for each case, a 4-panel PNG:
    CT  |  ground truth  |  nnU-Net prediction  |  tumour agreement map

and prints per-case Dice so the figure caption can be quoted directly.

Usage (venv active, nnU-Net environment variables set):

    python overlay_viewer.py --auto
        picks the best / median / worst tumour case out of the 98
        validation cases (read straight from summary.json) and saves 3 PNGs

    python overlay_viewer.py case_00011 case_00446
        specific cases

    python overlay_viewer.py case_00011 --interactive
        scrollable viewer with layer toggles, for showing people live

    python overlay_viewer.py case_00011 --slice 312
        force a particular axial slice instead of auto-picking

PNGs are written to results/figures/

Memory note: volumes are loaded in 24-slice chunks and cast to int16 / uint8
rather than nibabel's default float64. Peak RAM is ~450 MB instead of ~3.5 GB,
which matters on an 8 GB machine.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import nibabel as nib

# ---------------------------------------------------------------- paths -----

from paths import IMG_DIR, GT_DIR, VAL_DIR, FIG_DIR

# ------------------------------------------------------------- appearance ---

LABELS = {
    1: ("Kidney", (0.20, 0.85, 0.35)),
    2: ("Tumor",  (1.00, 0.15, 0.15)),
    3: ("Cyst",   (0.25, 0.55, 1.00)),
}

TP_COL = (0.15, 0.90, 0.35)   # both agree          -> model correct
FN_COL = (0.10, 0.55, 1.00)   # ground truth only   -> model MISSED it
FP_COL = (1.00, 0.45, 0.00)   # prediction only     -> model INVENTED it

WIN_LO, WIN_HI = -200.0, 400.0   # soft-tissue CT window, Hounsfield units
CHUNK = 24                        # slices per read, keeps RAM flat

FOOTER = ("nnU-Net v2.8.1 | ResEnc-M (nnUNetResEncUNetPlans_8G) | 3d_fullres | "
          "128x128x128 patches, batch 2 | fold 0 of 5, 390 train / 98 val | "
          "checkpoint_best @ epoch 61 | RTX 5060 Laptop 8 GB")

# ------------------------------------------------------------------ io ------

def _chunked(path, dtype):
    """Read a NIfTI volume in slabs, casting as we go so we never hold a
    float64 copy of a 600x512x512 volume in memory."""
    path = Path(path)
    if not path.exists():
        raise SystemExit("missing file: %s" % path)
    prox = nib.load(str(path)).dataobj
    out = np.empty(prox.shape, dtype=dtype)
    for i in range(0, prox.shape[0], CHUNK):
        out[i:i + CHUNK] = np.asarray(prox[i:i + CHUNK]).astype(dtype, copy=False)
    return out


def load_ct(case):
    return _chunked(IMG_DIR / ("%s_0000.nii.gz" % case), np.int16)


def load_gt(case):
    return _chunked(GT_DIR / ("%s.nii.gz" % case), np.uint8)


def load_pred(case):
    return _chunked(VAL_DIR / ("%s.nii.gz" % case), np.uint8)

# ---------------------------------------------------------------- maths -----

def dice(a, b):
    """Dice coefficient between two boolean masks. NaN if both are empty."""
    tot = int(a.sum()) + int(b.sum())
    if tot == 0:
        return float("nan")
    return 2.0 * int(np.logical_and(a, b).sum()) / tot


def all_dice(gt, pred):
    out = {}
    for lab in (1, 2, 3):
        out[lab] = dice(gt == lab, pred == lab)
    return out


def best_slice(gt, pred):
    """The axial slice showing the most tumour; falls back to kidney, then
    to whatever the model predicted, then to the middle of the volume."""
    for lab in (2, 1, 3):
        area = (gt == lab).sum(axis=(1, 2))
        if area.max() > 0:
            return int(area.argmax())
    area = (pred > 0).sum(axis=(1, 2))
    if area.max() > 0:
        return int(area.argmax())
    return gt.shape[0] // 2


def bbox(mask, pad=45):
    """Tight box around a 2D mask, padded. None if the mask is empty."""
    ys, xs = np.where(mask)
    if ys.size == 0:
        return None
    y0 = max(int(ys.min()) - pad, 0)
    y1 = min(int(ys.max()) + pad + 1, mask.shape[0])
    x0 = max(int(xs.min()) - pad, 0)
    x1 = min(int(xs.max()) + pad + 1, mask.shape[1])
    # square it off so the panels aren't weirdly stretched
    h, w = y1 - y0, x1 - x0
    if h > w:
        grow = (h - w) // 2
        x0 = max(x0 - grow, 0)
        x1 = min(x1 + grow, mask.shape[1])
    elif w > h:
        grow = (w - h) // 2
        y0 = max(y0 - grow, 0)
        y1 = min(y1 + grow, mask.shape[0])
    return y0, y1, x0, x1


def window(sl):
    """CT slice -> 0..1 greyscale using the soft-tissue window."""
    return np.clip((sl.astype(np.float32) - WIN_LO) / (WIN_HI - WIN_LO), 0.0, 1.0)


def tint(mask, color, alpha=0.45):
    """Boolean mask -> RGBA overlay."""
    out = np.zeros(mask.shape + (4,), dtype=np.float32)
    out[..., 0], out[..., 1], out[..., 2] = color
    out[..., 3] = mask.astype(np.float32) * alpha
    return out


def class_overlay(seg2d, alpha=0.45):
    rgba = np.zeros(seg2d.shape + (4,), dtype=np.float32)
    for lab, (_, col) in LABELS.items():
        m = seg2d == lab
        if m.any():
            rgba[m, 0], rgba[m, 1], rgba[m, 2] = col
            rgba[m, 3] = alpha
    return rgba


def error_overlay(gt2d, pr2d, lab=2, alpha=0.55):
    g, p = gt2d == lab, pr2d == lab
    rgba = np.zeros(gt2d.shape + (4,), dtype=np.float32)
    for mask, col in ((g & p, TP_COL), (g & ~p, FN_COL), (p & ~g, FP_COL)):
        if mask.any():
            rgba[mask, 0], rgba[mask, 1], rgba[mask, 2] = col
            rgba[mask, 3] = alpha
    return rgba

# --------------------------------------------------------------- figures ----

def fmt(v):
    return "n/a" if (v is None or math.isnan(v)) else "%.3f" % v


def save_figure(case, ct, gt, pred, z, scores, tag=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    ct_s, gt_s, pr_s = ct[z], gt[z], pred[z]
    box = bbox((gt_s > 0) | (pr_s > 0))
    if box:
        y0, y1, x0, x1 = box
        ct_s = ct_s[y0:y1, x0:x1]
        gt_s = gt_s[y0:y1, x0:x1]
        pr_s = pr_s[y0:y1, x0:x1]
    grey = window(ct_s)

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 10.1))
    (a_ct, a_gt), (a_pr, a_er) = axes

    for ax in axes.ravel():
        ax.imshow(grey, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("0.75")

    a_ct.set_title("CT, soft-tissue window", fontsize=11)

    a_gt.imshow(class_overlay(gt_s), interpolation="nearest")
    a_gt.set_title("Ground truth (manual annotation)", fontsize=11)

    a_pr.imshow(class_overlay(pr_s), interpolation="nearest")
    a_pr.set_title("nnU-Net prediction", fontsize=11)

    a_er.imshow(error_overlay(gt_s, pr_s, 2), interpolation="nearest")
    a_er.set_title("Tumour: where the model is wrong", fontsize=11)

    a_gt.legend(
        handles=[Patch(facecolor=c, alpha=0.75, label=n) for n, c in LABELS.values()],
        loc="lower center", bbox_to_anchor=(0.5, -0.075), ncol=3,
        frameon=False, fontsize=9)

    a_er.legend(
        handles=[Patch(facecolor=TP_COL, alpha=0.8, label="correct"),
                 Patch(facecolor=FN_COL, alpha=0.8, label="missed (false neg)"),
                 Patch(facecolor=FP_COL, alpha=0.8, label="invented (false pos)")],
        loc="lower center", bbox_to_anchor=(0.5, -0.075), ncol=3,
        frameon=False, fontsize=9)

    fig.suptitle(
        "%s   |   axial slice %d   |   Dice  kidney %s   tumour %s   cyst %s"
        % (case, z, fmt(scores.get(1)), fmt(scores.get(2)), fmt(scores.get(3))),
        fontsize=12.5, y=0.975)
    fig.text(0.5, 0.013, FOOTER, ha="center", fontsize=7.0, color="0.45")
    fig.subplots_adjust(left=0.035, right=0.965, top=0.905, bottom=0.075,
                        wspace=0.06, hspace=0.22)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / ("%s%s_overlay.png" % (case, tag))
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out

# ----------------------------------------------------------- interactive ----

def interactive(case, ct, gt, pred, scores, z0):
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Slider, CheckButtons
    from matplotlib.patches import Patch

    nz = ct.shape[0]
    fig, ax = plt.subplots(figsize=(8.2, 8.6))
    plt.subplots_adjust(left=0.26, bottom=0.12, top=0.92)

    base = ax.imshow(window(ct[z0]), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    l_gt = ax.imshow(class_overlay(gt[z0]), interpolation="nearest")
    l_pr = ax.imshow(class_overlay(pred[z0]), interpolation="nearest")
    l_er = ax.imshow(error_overlay(gt[z0], pred[z0], 2), interpolation="nearest")
    l_pr.set_visible(False)
    l_er.set_visible(False)
    ax.set_xticks([]); ax.set_yticks([])

    def title(z):
        ax.set_title("%s   slice %d / %d\nDice  kidney %s   tumour %s   cyst %s"
                     % (case, z, nz - 1, fmt(scores.get(1)),
                        fmt(scores.get(2)), fmt(scores.get(3))), fontsize=11)
    title(z0)

    ax.legend(handles=[Patch(facecolor=c, alpha=0.75, label=n) for n, c in LABELS.values()]
                      + [Patch(facecolor=FN_COL, alpha=0.8, label="missed"),
                         Patch(facecolor=FP_COL, alpha=0.8, label="invented")],
              loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=5,
              frameon=False, fontsize=8.5)

    s_ax = plt.axes([0.26, 0.045, 0.62, 0.03])
    slider = Slider(s_ax, "slice", 0, nz - 1, valinit=z0, valstep=1)

    c_ax = plt.axes([0.02, 0.60, 0.21, 0.18])
    checks = CheckButtons(c_ax, ["Ground truth", "Prediction", "Tumour errors"],
                          [True, False, False])

    def redraw(_=None):
        z = int(slider.val)
        base.set_data(window(ct[z]))
        l_gt.set_data(class_overlay(gt[z]))
        l_pr.set_data(class_overlay(pred[z]))
        l_er.set_data(error_overlay(gt[z], pred[z], 2))
        title(z)
        fig.canvas.draw_idle()

    def toggle(label):
        {"Ground truth": l_gt, "Prediction": l_pr, "Tumour errors": l_er}[label] \
            .set_visible(not {"Ground truth": l_gt, "Prediction": l_pr,
                              "Tumour errors": l_er}[label].get_visible())
        fig.canvas.draw_idle()

    def on_key(ev):
        if ev.key in ("right", "up"):
            slider.set_val(min(int(slider.val) + 1, nz - 1))
        elif ev.key in ("left", "down"):
            slider.set_val(max(int(slider.val) - 1, 0))
        elif ev.key == "pageup":
            slider.set_val(min(int(slider.val) + 10, nz - 1))
        elif ev.key == "pagedown":
            slider.set_val(max(int(slider.val) - 10, 0))

    slider.on_changed(redraw)
    checks.on_clicked(toggle)
    fig.canvas.mpl_connect("key_press_event", on_key)
    plt.show()

# -------------------------------------------------------------- case pick ---

def auto_pick():
    """Read summary.json and return (case, tag) for the best, median and
    worst tumour Dice among cases that actually contain a tumour."""
    sp = VAL_DIR / "summary.json"
    if not sp.exists():
        raise SystemExit("no summary.json at %s - run nnUNetv2_train --val first" % sp)
    data = json.load(open(sp))
    rows = []
    for c in data["metric_per_case"]:
        m = c["metrics"]["2"]
        if m["n_ref"] > 0 and not math.isnan(m["Dice"]):
            name = Path(c["reference_file"]).name.replace(".nii.gz", "")
            rows.append((name, m["Dice"]))
    if not rows:
        raise SystemExit("no tumour cases found in summary.json")
    rows.sort(key=lambda r: r[1])
    best, med, worst = rows[-1], rows[len(rows) // 2], rows[0]
    print("tumour Dice across %d validation cases with a tumour present:" % len(rows))
    print("   best   %s  %.4f" % (best[0], best[1]))
    print("   median %s  %.4f" % (med[0], med[1]))
    print("   worst  %s  %.4f" % (worst[0], worst[1]))
    print()
    return [(best[0], "_best"), (med[0], "_median"), (worst[0], "_worst")]

# ------------------------------------------------------------------ main ----

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cases", nargs="*", help="e.g. case_00011")
    ap.add_argument("--auto", action="store_true",
                    help="pick best/median/worst tumour case from summary.json")
    ap.add_argument("--interactive", action="store_true",
                    help="open a scrollable viewer instead of saving a PNG")
    ap.add_argument("--slice", type=int, default=None,
                    help="force this axial slice")
    args = ap.parse_args()

    tags = {}
    cases = list(args.cases)
    if args.auto or not cases:
        for name, tag in auto_pick():
            if name not in cases:
                cases.append(name)
            tags[name] = tag

    for case in cases:
        print("=== %s" % case)
        gt = load_gt(case)
        pred = load_pred(case)
        if gt.shape != pred.shape:
            print("   SHAPE MISMATCH gt %s vs pred %s - skipping" % (gt.shape, pred.shape))
            continue
        ct = load_ct(case)
        if ct.shape != gt.shape:
            print("   warning: CT %s vs label %s" % (ct.shape, gt.shape))

        scores = all_dice(gt, pred)
        for lab in (1, 2, 3):
            name = LABELS[lab][0]
            present = int((gt == lab).sum())
            predvox = int((pred == lab).sum())
            print("   %-7s Dice %s   gt voxels %8d   predicted %8d"
                  % (name, fmt(scores[lab]), present, predvox))

        z = args.slice if args.slice is not None else best_slice(gt, pred)

        if args.interactive:
            interactive(case, ct, gt, pred, scores, z)
        else:
            out = save_figure(case, ct, gt, pred, z, scores, tags.get(case, ""))
            print("   saved %s" % out)
        print()

        del ct, gt, pred


if __name__ == "__main__":
    main()
