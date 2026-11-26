# KiTS23 nnU-Net baseline

A 3D kidney, tumour and cyst segmentation baseline on the public [KiTS23](https://kits-challenge.org/kits23/) CT dataset, trained with [nnU-Net v2](https://github.com/MIC-DKFZ/nnUNet) (residual-encoder preset) on a single 8 GB laptop GPU. The repository holds the configuration, analysis scripts and results. It holds no image data and no model weights.

Work done at the Fenster Lab, Robarts Research Institute, Western University.

## Results (fold 0, 98 held-out cases)

> **Status:** > Training finished at 100 epochs. Epoch 99 rows are from full validation of the final model on all 98 fold 0 cases.

| Class | Model | Dice | Surface Dice @ 2 mm | HD95 median (mm) | HD95 mean (mm) |
|---|---|---|---|---|---|
| Kidney | epoch 61 | 0.937 | 0.888 | 4.2 | 53.7 |
| Tumour | epoch 61 | 0.612 | 0.518 | 77.5 | 100.3 |
| Cyst † | epoch 61 | 0.499 | 0.521 | 110.3 | 101.9 |
| Kidney | epoch 99 | 0.947 | 0.905 | see CSV | 33.3 |
| Tumour | epoch 99 | 0.708 | 0.629 | see CSV | 81.6 |
| Cyst † | epoch 99 | 0.557 | 0.626 | see CSV | 71.8 |

† Averaged over the 44 of 98 cases that contain a cyst. nnU-Net's own `summary.json` averages over all 98 and reports 0.244, because cases with no cyst score zero when the model predicts a few stray voxels.

Training curve: the moving-average validation pseudo-Dice rose from **0.7098 at epoch 61 to 0.7406 at epoch 99**, and the best checkpoint was the final epoch. Full per-epoch values are in [`results/training_curve.csv`](results/training_curve.csv).

![Training progress](results/figures/training_progress.png)

## Findings

1. **The first run was stopped before convergence.** At epoch 61 validation loss was still falling and the learning rate (polynomial decay over 100 epochs) had not annealed. Finishing the run improved validation Dice.
2. **Tumours are found, but small ones are outlined badly.** The model overlaps the true tumour in 97 of 98 cases, including 18 of the 19 smallest. Dice and surface Dice both collapse in the smallest fifth of tumours (median ~1,900 voxels): mean Dice 0.31 against 0.60 to 0.78 for the other size groups. Because surface Dice drops the same way, this is real boundary error and not only Dice's bias against small objects.
3. **Stray predictions far from the organ.** Kidney HD95 has a median of 4.2 mm but a mean of 53.7 mm: 29 of 98 cases contain a prediction tens of millimetres from the kidney. A few stray voxels barely change Dice but dominate distance metrics, so medians are reported alongside means.

![Example cases](results/figures/case_00491_median_overlay.png)

Green: correct. Blue: missed. Orange: predicted but not in the ground truth. More in [`results/figures`](results/figures).

## Setup used

| | |
|---|---|
| Framework | nnU-Net v2.8.1, PyTorch 2.11.0 (CUDA 12.8), Python 3.11 |
| Architecture | Residual-encoder U-Net, `nnUNetPlannerResEncM`, re-planned for 8 GB (`nnUNetResEncUNetPlans_8G`) |
| Configuration | `3d_fullres`, 128 x 128 x 128 patches, batch size 2, spacing 1.0 x 0.78 x 0.78 mm |
| Loss | Dice + cross-entropy, deep supervision |
| Optimizer | SGD, Nesterov momentum 0.99, LR 0.01 with polynomial decay, weight decay 3e-5, 250 iterations per epoch |
| Intensity | `CTNormalization`: clip to -58 to 302 HU (0.5 / 99.5 foreground percentiles), z-score with mean 103.1, std 73.4 |
| Data | 488 of 489 KiTS23 training cases (one lacked a segmentation in the download); 5-fold split, fold 0 = 390 train / 98 validation |
| Hardware | RTX 5060 Laptop GPU (8 GB), 8 GB system RAM, Windows 11 |
| Time | Preprocessing ~6 h; training ~650 to 760 s per epoch (~20 h for 100 epochs); validation ~6.5 h |

The exact plans, split and dataset fingerprint are in [`configs/`](configs).

## Model weights

Weights are not stored in git (about 820 MB each).

- `checkpoint_final.pth`, fold 0, epoch 99: **LINK TO BE ADDED**

Put it in `$nnUNet_results/Dataset220_KiTS2023/nnUNetTrainer_100epochs__nnUNetResEncUNetPlans_8G__3d_fullres/fold_0/`, and copy `configs/nnUNetResEncUNetPlans_8G.json` (renamed to `plans.json`) and `configs/dataset.json` into the folder above `fold_0`. `nnUNetv2_predict` can then use it.

## Reproducing

1. **Install.** PyTorch for your CUDA version, then `pip install -r requirements.txt`.
2. **Environment variables** (nnU-Net requires these; the scripts here read them too):
   ```powershell
   setx nnUNet_raw "D:\work\nnunet\raw"
   setx nnUNet_preprocessed "D:\work\nnunet\preprocessed"
   setx nnUNet_results "D:\work\nnunet\results"
   setx KITS23_DIR "D:\work\kits23\dataset"
   ```
   Open a new terminal afterwards.
3. **Download KiTS23** following the [official repository](https://github.com/neheller/kits23).
4. **Convert to nnU-Net layout** (hardlinks, no second copy of the data):
   ```
   python scripts/convert_kits.py
   ```
5. **Plan and preprocess** for an 8 GB GPU:
   ```
   nnUNetv2_plan_and_preprocess -d 220 --verify_dataset_integrity
   nnUNetv2_plan_experiment -d 220 -pl nnUNetPlannerResEncM -gpu_memory_target 8 -overwrite_plans_name nnUNetResEncUNetPlans_8G
   nnUNetv2_preprocess -d 220 -plans_name nnUNetResEncUNetPlans_8G -c 3d_fullres -np 1
   ```
6. **Train and validate:**
   ```
   nnUNetv2_train 220 3d_fullres 0 -p nnUNetResEncUNetPlans_8G -tr nnUNetTrainer_100epochs
   ```
   Validation runs automatically at the end. To rerun it: add `--val`.
7. **Analysis:**
   ```
   python scripts/full_metrics.py          # Dice, IoU, HD95, ASSD, surface Dice per case and class
   python scripts/tumour_detection.py      # detection vs delineation by tumour size
   python scripts/tumour_size.py           # Spearman correlation, tumour volume vs Dice
   python scripts/overlay_viewer.py --auto # best / median / worst overlay figures
   ```

## Scripts

| Script | What it does |
|---|---|
| `paths.py` | Every path, read from nnU-Net's environment variables |
| `convert_kits.py` | KiTS23 download to nnU-Net `Dataset220` layout via hardlinks |
| `full_metrics.py` | Per-case Dice, IoU, HD95, ASSD, surface Dice at 1 and 2 mm; resumable; writes `results/full_metrics.csv` |
| `tumour_detection.py` | Detection rate vs Dice by tumour-size quintile, and an estimate of Dice's small-object bias |
| `tumour_size.py` | Spearman correlation between tumour volume and Dice |
| `tumour_dist.py` | Distribution of tumour Dice across cases |
| `fair_dice.py` | Per-class Dice restricted to cases where the class exists |
| `connected_components.py` | Counts disconnected predicted regions per case |
| `overlay_viewer.py` | Ground truth vs prediction figures and an interactive viewer |
| `kidney_viewer.py` | Interactive CT viewer with kidney, tumour, cyst and bone layers |

## Practical notes

- **RAM during preprocessing.** With 8 GB of system RAM, nnU-Net's default 8 worker processes run out of memory. Use `-np 1` and a large page file.
- **Checkpoints are written every 50 epochs.** `--c` resumes from the last saved checkpoint, so an interruption at epoch 70 resumes from 50.
- **Keep the training window visible.** On Windows 11, a training process launched in a hidden or background window was throttled from ~650 s to ~3,700 s per epoch.
- **Validation needs the process to stay alive.** Closing the window or sleeping the laptop mid-validation leaves a mix of old and new predictions; rerun with `--val`.
- **Pseudo-Dice is noisy.** It is measured on a sample of patches each epoch. Only its moving average is meaningful; report Dice from full validation.

## Limitations

- One fold only, so no cross-validated estimate or variance across folds.
- No post-processing. nnU-Net can test removing small disconnected regions (`nnUNetv2_find_best_configuration`), which would likely reduce HD95 but has not been evaluated here.
- The small-object Dice bias estimate assumes spherical tumours and isotropic voxels.
- Hardware limited patch size and batch size below nnU-Net's defaults for this dataset.

## Next steps

- Longer training on fold 0, then all five folds.
- Evaluate nnU-Net's connected-component post-processing.
- Two-stage pipeline: localise the kidney, then segment the tumour inside a cropped region at higher resolution.
- Compare against UNETR++ under the same split and metrics.

## References

- Isensee F, Jaeger PF, Kohl SAA, Petersen J, Maier-Hein KH. nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. *Nature Methods* 18, 203–211 (2021).
- Isensee F, et al. nnU-Net Revisited: A Call for Rigorous Validation in 3D Medical Image Segmentation. MICCAI 2024. arXiv:2404.09556.
- KiTS23 challenge: https://kits-challenge.org/kits23/ and https://github.com/neheller/kits23 (see there for data terms and citation).
