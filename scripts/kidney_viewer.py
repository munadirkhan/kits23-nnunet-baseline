#!/usr/bin/env python
"""
kidney_viewer.py - scroll through a KiTS23 CT scan with coloured anatomy layers.

    python kidney_viewer.py                # first case in the dataset
    python kidney_viewer.py case_00011     # a specific case

Controls
    slider / arrow keys   move through axial slices
    PageUp / PageDown     jump 10 slices
    checkboxes            toggle each layer
    Tumour only           hide everything except the tumour
    Show all              turn every layer back on

Layers: kidney (green), tumour (red), cyst (blue), bone (yellow, CT > 300 HU).
"""

import glob
import os
import sys

import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, CheckButtons, Button

from paths import KITS23_DIR
DATASET = str(KITS23_DIR)
WIN_LO, WIN_HI = -200.0, 400.0
CHUNK = 24

# ------------------------------------------------------------------ load ----

arg = sys.argv[1] if len(sys.argv) > 1 else None
if arg and os.path.isdir(arg):
    case_dir = arg
elif arg:
    case_dir = os.path.join(DATASET, arg)
else:
    found = sorted(glob.glob(os.path.join(DATASET, "case_*")))
    if not found:
        raise SystemExit("no cases found in %s" % DATASET)
    case_dir = found[0]

case = os.path.basename(case_dir)
img_path = os.path.join(case_dir, "imaging.nii.gz")
seg_path = os.path.join(case_dir, "segmentation.nii.gz")
for p in (img_path, seg_path):
    if not os.path.exists(p):
        raise SystemExit("missing file: %s" % p)


def chunked(path, dtype):
    """Read in slabs and cast as we go, so an 8 GB machine stays happy."""
    prox = nib.load(path).dataobj
    out = np.empty(prox.shape, dtype=dtype)
    for i in range(0, prox.shape[0], CHUNK):
        out[i:i + CHUNK] = np.asarray(prox[i:i + CHUNK]).astype(dtype, copy=False)
    return out


print("loading %s ..." % case)
img = chunked(img_path, np.int16)
seg = chunked(seg_path, np.uint8)
NZ = img.shape[0]
print("  volume %s, labels present: %s" % (img.shape, sorted(np.unique(seg).tolist())))

# ---------------------------------------------------------------- layers ----

LAYERS = [
    ("Kidney", lambda z: seg[z] == 1,    (0.20, 0.85, 0.35)),
    ("Tumour", lambda z: seg[z] == 2,    (1.00, 0.15, 0.15)),
    ("Cyst",   lambda z: seg[z] == 3,    (0.25, 0.55, 1.00)),
    ("Bone",   lambda z: img[z] > 300,   (1.00, 0.85, 0.20)),
]
NAMES = [n for n, _, _ in LAYERS]


def window(sl):
    return np.clip((sl.astype(np.float32) - WIN_LO) / (WIN_HI - WIN_LO), 0.0, 1.0)


def rgba(mask, color, alpha=0.55):
    out = np.zeros(mask.shape + (4,), dtype=np.float32)
    out[..., 0], out[..., 1], out[..., 2] = color
    out[..., 3] = mask.astype(np.float32) * alpha
    return out


# best starting slice: the one with the most tumour, else the most kidney
def start_slice():
    for lab in (2, 1):
        area = (seg == lab).sum(axis=(1, 2))
        if area.max() > 0:
            return int(area.argmax())
    return NZ // 2


z0 = start_slice()

# ------------------------------------------------------------------ plot ----

fig, ax = plt.subplots(figsize=(8.4, 8.8))
plt.subplots_adjust(left=0.26, bottom=0.14, top=0.93)

base = ax.imshow(window(img[z0]), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
overlays = [ax.imshow(rgba(fn(z0), col), interpolation="nearest")
            for _, fn, col in LAYERS]
ax.set_xticks([])
ax.set_yticks([])


def title(z):
    present = [n for (n, fn, _) in LAYERS[:3] if fn(z).any()]
    ax.set_title("%s   slice %d / %d\n%s"
                 % (case, z, NZ - 1,
                    ("visible here: " + ", ".join(present)) if present
                    else "no labelled structures on this slice"),
                 fontsize=11)


title(z0)

s_ax = plt.axes([0.26, 0.055, 0.62, 0.03])
slider = Slider(s_ax, "slice", 0, NZ - 1, valinit=z0, valstep=1)

c_ax = plt.axes([0.02, 0.58, 0.20, 0.20])
checks = CheckButtons(c_ax, NAMES, [True] * len(NAMES))

b1_ax = plt.axes([0.02, 0.49, 0.20, 0.055])
b2_ax = plt.axes([0.02, 0.42, 0.20, 0.055])
btn_tumour = Button(b1_ax, "Tumour only")
btn_all = Button(b2_ax, "Show all")


def redraw(_=None):
    z = int(slider.val)
    base.set_data(window(img[z]))
    for im, (_, fn, col) in zip(overlays, LAYERS):
        im.set_data(rgba(fn(z), col))
    title(z)
    fig.canvas.draw_idle()


def toggle(label):
    i = NAMES.index(label)
    overlays[i].set_visible(not overlays[i].get_visible())
    fig.canvas.draw_idle()


def set_states(states):
    for i, want in enumerate(states):
        if checks.get_status()[i] != want:
            checks.set_active(i)        # fires toggle() and flips visibility
    fig.canvas.draw_idle()


def on_tumour(_):
    set_states([False, True, False, False])


def on_all(_):
    set_states([True] * len(NAMES))


def on_key(ev):
    if ev.key in ("right", "up"):
        slider.set_val(min(int(slider.val) + 1, NZ - 1))
    elif ev.key in ("left", "down"):
        slider.set_val(max(int(slider.val) - 1, 0))
    elif ev.key == "pageup":
        slider.set_val(min(int(slider.val) + 10, NZ - 1))
    elif ev.key == "pagedown":
        slider.set_val(max(int(slider.val) - 10, 0))


slider.on_changed(redraw)
checks.on_clicked(toggle)
btn_tumour.on_clicked(on_tumour)
btn_all.on_clicked(on_all)
fig.canvas.mpl_connect("key_press_event", on_key)

plt.show()
