# Migrating from Upstream

This guide helps users transition from the original [NVlabs/stylegan2-ada-pytorch](https://github.com/NVlabs/stylegan2-ada-pytorch) to this fork.

## Quick Comparison

| Feature | Upstream (NVlabs) | This Fork |
|---------|-------------------|-----------|
| Resume from latest | Manual path required | `--resume=latest` |
| Resume kimg | Manual `--kimg` calculation | Automatic |
| Resume augment_p | Manual `--p` calculation | Automatic |
| Sample image format | PNG | JPG (smaller) |
| EMA rampup control | Config-dependent | `--cfg=auto_norp` to disable |
| Mapping depth override | Edit config dict | `--cfg_map=N` |
| CIFAR tuning | `--cfg=cifar` only | `--cifar_tune=True` on any config |
| Colab persistence | Manual Drive sync | `--drive_backup=<path>` |
| PyTorch 2.x | Not supported | Fully supported |
| Output directory | `os.path` | `pathlib` (cleaner) |

## Command Mapping

### Resuming Training

**Upstream:**
```bash
# Find the latest checkpoint manually
ls -t ~/runs/00001-*/network-snapshot-*.pkl | head -1

# Calculate kimg from filename (e.g., 5000 from network-snapshot-005000.pkl)
# Check log.txt for last augment value

python train.py --outdir=~/runs --data=~/dataset.zip \
    --resume=~/runs/00001-run/network-snapshot-005000.pkl \
    --kimg=5000 \
    --p=0.35
```

**This fork:**
```bash
python train.py --outdir=~/runs --data=~/dataset.zip --resume=latest
# That's it. kimg and augment_p are auto-detected.
```

### Transfer Learning

**Upstream and this fork (same):**
```bash
python train.py --outdir=~/runs --data=~/dataset.zip --resume=ffhq1024
```

### CIFAR-10 Training

**Upstream:**
```bash
python train.py --outdir=~/runs --data=~/cifar10.zip --cfg=cifar --cond=1
```

**This fork (same, plus option to apply CIFAR tuning to other configs):**
```bash
# Same as upstream:
python train.py --outdir=~/runs --data=~/cifar10.zip --cfg=cifar --cond=1

# Or apply CIFAR tuning to auto config:
python train.py --outdir=~/runs --data=~/small-images.zip --cfg=auto --cifar_tune=True
```

### Reducing Mapping Network Depth

**Upstream:**
```bash
# Edit train.py, modify cfg_specs dict, change 'map' value
# Or accept the default (8 for paper configs, 2 for auto/cifar)
```

**This fork:**
```bash
python train.py --outdir=~/runs --data=~/dataset.zip --cfg_map=4
```

### Disabling EMA Rampup

**Upstream:**
```bash
# Not directly exposed; requires code modification
```

**This fork:**
```bash
python train.py --outdir=~/runs --data=~/dataset.zip --cfg=auto_norp
```

## Dataset Compatibility

**Good news:** Datasets are fully compatible. No conversion needed.

- Same ZIP format
- Same `dataset.json` structure
- Same image requirements

## Pretrained Model Compatibility

**Good news:** Pretrained models are fully compatible.

- All NVlabs pretrained `.pkl` files work with this fork
- Checkpoints saved by this fork work with upstream NVlabs code
- Transfer learning sources (`ffhq256`, `ffhq512`, etc.) are identical

## Configuration File Compatibility

The `training_options.json` saved in each run directory is compatible in both directions. You can:

- Resume an upstream run with this fork
- Resume a fork run with upstream (manual `--kimg` and `--p` required)

## What Has NOT Changed

- Core training algorithm (StyleGAN2-ADA)
- Loss functions
- Network architectures (Generator, Discriminator)
- Data loading pipeline
- Metric computation (FID, etc.)
- Data augmentation pipelines
- Command-line interface (all upstream args still work)

## Recommended Migration Path

1. **Update your training script** to use `--resume=latest` instead of manual checkpoint management
2. **Remove manual `--kimg` and `--p`** calculations (now automatic)
3. **Add `--drive_backup`** if running on Colab
4. **Optionally use `--cfg_map`** to tune mapping depth without code edits
5. **Update PyTorch** to 2.x if desired (now supported)

## Getting Help

- **Fork features:** See [FORK_FEATURES.md](FORK_FEATURES.md)
- **Colab usage:** See [COLAB_GUIDE.md](COLAB_GUIDE.md)
- **Issues:** [GitHub Issues](https://github.com/woctezuma/stylegan2-ada-pytorch/issues)
