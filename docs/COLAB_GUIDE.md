# Google Colab Guide

This guide covers recommended settings and best practices for training StyleGAN2-ADA on Google Colab using this fork.

## GPU Memory Reference

Colab provides different GPUs depending on availability. Here are recommended batch sizes for each:

| GPU | VRAM | 256x256 | 512x512 | 1024x1024 |
|-----|------|---------|---------|-----------|
| T4  | 16 GB | `--batch=16` | `--batch=8` | `--batch=4` |
| P100 | 16 GB | `--batch=16` | `--batch=8` | `--batch=4` |
| V100 | 16 GB | `--batch=24` | `--batch=12` | `--batch=6` |
| A100 | 40 GB | `--batch=48` | `--batch=24` | `--batch=12` |

## Recommended Configurations

### For 256x256 datasets (e.g., FFHQ-256, LSUN)
```bash
python train.py --outdir=/content/drive/MyDrive/runs --data=/content/dataset.zip \
    --cfg=auto --batch=16 --mirror=1 --resume=latest --snap=10
```

### For 512x512 datasets (e.g., AFHQ, BreCaHAD)
```bash
python train.py --outdir=/content/drive/MyDrive/runs --data=/content/dataset.zip \
    --cfg=auto --batch=8 --mirror=1 --resume=latest --snap=10
```

### For 1024x1024 datasets (e.g., FFHQ, MetFaces)
```bash
python train.py --outdir=/content/drive/MyDrive/runs --data=/content/dataset.zip \
    --cfg=auto --batch=4 --mirror=1 --resume=latest --snap=10
```

### For CIFAR-10 (32x32)
```bash
python train.py --outdir=/content/drive/MyDrive/runs --data=/content/cifar10.zip \
    --cfg=cifar --batch=64 --cond=1 --resume=latest --snap=10
```

## Out of Memory (OOM) Recovery

If you encounter CUDA OOM errors:

1. **Reduce batch size**: Halve the `--batch` value (e.g., `--batch=8` → `--batch=4`)
2. **Use `fp32=False`** (default): Mixed-precision training uses less memory
3. **Reduce `--cfg_map`**: Lower mapping network depth (e.g., `--cfg_map=2`)
4. **Clear cache and restart**: Runtime → Restart runtime, then re-run with `--resume=latest`

## Session Disconnect Recovery

Colab sessions can disconnect. This fork makes recovery easy:

1. Re-connect to the runtime
2. Re-mount Google Drive
3. Re-run the training command with `--resume=latest`

The fork automatically:
- Finds the latest checkpoint across all runs
- Restores the correct `kimg` (training progress)
- Restores the augmentation strength (`augment_p`)

## Using Drive Backup

To automatically back up checkpoints to Google Drive as they're created:

```bash
python train.py --outdir=/content/runs --data=/content/dataset.zip \
    --drive_backup=/content/drive/MyDrive/stylegan2-backups \
    --resume=latest
```

This copies network snapshots, sample images, and logs to Drive after each snapshot interval, protecting against session crashes.

## Tips for Faster Training

1. **Use smaller datasets**: Training time scales with dataset size
2. **Lower resolution**: 256x256 trains ~4x faster than 1024x1024
3. **Increase `--snap`**: Less frequent snapshots = less overhead (e.g., `--snap=20`)
4. **Disable metrics**: Remove `--metrics` or set `--metrics=none` during training, compute FID separately
5. **Use `--cfg=auto_norp`**: Skips EMA rampup for faster initial results

## Monitoring Training

### View sample images in Colab
```python
import glob
from PIL import Image
from IPython.display import display

runs = sorted(glob.glob('/content/drive/MyDrive/runs/0*'))
latest = runs[-1]
fakes = sorted(glob.glob(f'{latest}/fakes*.jpg'))
display(Image.open(fakes[-1]))
```

### Check training progress
```python
!tail -5 /content/drive/MyDrive/runs/0*/log.txt
```

### TensorBoard (optional)
```python
%load_ext tensorboard
*tensorboard --logdir=/content/drive/MyDrive/runs
```
