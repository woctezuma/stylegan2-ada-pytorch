# Fork Features

This document describes all features added in this fork compared to the upstream [NVlabs/stylegan2-ada-pytorch](https://github.com/NVlabs/stylegan2-ada-pytorch).

## Table of Contents

- [Auto-Resume from Latest Checkpoint](#auto-resume)
- [Automatic KIMG Resume](#automatic-kimg-resume)
- [Automatic Augmentation Strength Resume](#automatic-augmentation-resume)
- [Manual Augmentation Override](#manual-augmentation-override)
- [JPG Output Format](#jpg-output)
- [auto_norp Config](#auto_norp-config)
- [Mapping Network Depth Override](#mapping-network-depth)
- [CIFAR Architecture Tuning](#cifar-tuning)
- [Google Drive Backup](#drive-backup)
- [PyTorch 2.x Support](#pytorch-support)

---

## Auto-Resume {#auto-resume}

Automatically resume training from the latest checkpoint across all runs in the output directory.

```bash
python train.py --outdir=~/runs --data=~/dataset.zip --resume=latest
```

**How it works:** Scans `--outdir` for all `network-snapshot-*.pkl` files in numbered run directories (`00000-*`, `00001-*`, etc.) and resumes from the one with the highest kimg value.

---

## Automatic KIMG Resume {#automatic-kimg-resume}

When resuming, the training progress (`kimg`) is automatically extracted from the checkpoint filename.

**Example:** Resuming from `network-snapshot-005000.pkl` automatically sets `cur_nimg = 5000 * 1000`, so training continues from 5000 kimg instead of starting over.

No additional flags needed — works automatically with `--resume=latest` or `--resume=<path>`.

---

## Automatic Augmentation Resume {#automatic-augmentation-resume}

When resuming with ADA (adaptive discriminator augmentation), the current augmentation strength `p` is automatically parsed from the training log.

**How it works:** Reads `log.txt` from the checkpoint's run directory, finds the last `augment` value in the tick logs, and restores it.

No additional flags needed — works automatically when `ada_target` is set and `augment_p` is not manually specified.

---

## Manual Augmentation Override {#manual-augmentation-override}

Manually set the augmentation strength when resuming:

```bash
python train.py --outdir=~/runs --data=~/dataset.zip --resume=latest --p=0.3
```

Use this when you want to override the automatically-detected augmentation strength.

---

## JPG Output {#jpg-output}

Sample images are saved as JPG instead of PNG for smaller file sizes and faster I/O.

**Affected files:** `reals.jpg`, `fakes_init.jpg`, `fakesXXXXXX.jpg`

**Benefit:** ~10x smaller files, faster snapshot saving, less Drive storage used.

---

## auto_norp Config {#auto_norp-config}

A variant of the `auto` config that disables EMA rampup:

```bash
python train.py --outdir=~/runs --data=~/dataset.zip --cfg=auto_norp
```

**Difference from `auto`:**
| Feature | `auto` | `auto_norp` |
|---------|--------|-------------|
| EMA rampup | 0.05 | None |
| Use case | Standard training | Faster initial results, fine-tuning |

---

## Mapping Network Depth {#mapping-network-depth}

Override the mapping network depth (number of layers):

```bash
python train.py --outdir=~/runs --data=~/dataset.zip --cfg_map=4
```

**Default values by config:**
| Config | Default map depth |
|--------|-------------------|
| `auto`, `auto_norp` | 2 |
| `stylegan2`, `paper256`, `paper512`, `paper1024` | 8 |
| `cifar` | 2 |

**Use case:** Reduce to 2-4 for faster training on small datasets; increase to 8 for maximum quality.

---

## CIFAR Architecture Tuning {#cifar-tuning}

Enforce CIFAR-specific architecture optimizations on any config:

```bash
python train.py --outdir=~/runs --data=~/dataset.zip --cfg=auto --cifar_tune=True
```

**What it does:**
- Disables path length regularization (`pl_weight=0`)
- Disables style mixing (`style_mixing_prob=0`)
- Uses original (non-residual) discriminator architecture

**Use case:** Training on small images (< 64x64) or datasets where CIFAR-style tuning helps.

---

## Drive Backup {#drive-backup}

Automatically back up checkpoints to Google Drive during training:

```bash
python train.py --outdir=/content/runs --data=/content/dataset.zip \
    --drive_backup=/content/drive/MyDrive/backups
```

**Backed up files:**
- `network-snapshot-*.pkl` (model checkpoints)
- `fakes*.jpg` (sample images)
- `log.txt` (training log)
- `stats.jsonl` (metrics)

**When:** After each network snapshot interval.

**Use case:** Protect against Colab session crashes. Even if the session dies, your checkpoints are safe on Drive.

---

## PyTorch Support {#pytorch-support}

Compatible with PyTorch 1.10+ through 2.x:

- PyTorch 1.10, 1.11, 1.12, 1.13
- PyTorch 2.0, 2.1, 2.2

**Key fixes:**
- Updated `conv2d_gradfix` for PyTorch 1.11+
- Ported `grid_sample_gradfix` to new API
- Fixed custom ops compilation for PyTorch 1.12+
