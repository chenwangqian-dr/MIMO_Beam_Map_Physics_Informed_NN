# Checkpoints

The pipeline is designed to run in stages:

```text
LOS checkpoint -> REF block checkpoint -> exported FV predictions -> SCATTER checkpoint
```

## LOS Checkpoints

LOS training entry:

```bash
python run.py los-train --model-type dense_m --block-layout simple4
```

LOS evaluation entry:

```bash
python run.py los-perf --model-type dense_m --block-layout simple4 --block-checkpoint-path NN_LOS/models/MIMO_Mnet_Dense_LOS_block_simple4_100.pth
```

The LOS model learns the direct LOS propagation and a height/environment representation. Its checkpoint can be used to initialize the REF branch.

Typical output directory:

```text
NN_LOS/models/
```

The LOS block checkpoint is saved as a wrapped dictionary rather than only a raw `state_dict`. It contains:

```text
state_dict       neural-network weights
obs_map          expanded height map, usually [1, 1, 64, 64]
height_blocks    learned block heights
free_height_map  learned per-cell free-space heights
block_id_map     LOS block layout used during LOS training
block_layout     layout name, when available
```

## REF Checkpoints

REF training entry:

```bash
python run.py ref-train --model-type dense_m --block-layout simple4 --pretrain-path NN_LOS/models/MIMO_Mnet_Dense_LOS_block_simple4_100.pth
```

REF evaluation entry:

```bash
python run.py ref-perf --model-type dense_m --block-layout simple4 --block-checkpoint-path NN_REF/model_ref/MIMO_MTX_ref_m_block_plus_simple4_50.pth
```

REF adds the reflection branch and learns block-based environment parameters. It can initialize from a LOS checkpoint. In the open-source version, missing default LOS pretrained checkpoints are skipped when possible, so the REF model can still be trained from its initialized parameters.

Typical output directory:

```text
NN_REF/model_ref/
```

The REF block checkpoint is required before the SCATTER branch can export FV predictions. If `block_checkpoint_path` points to a missing file, the SCATTER export step will raise a clear file-not-found error.

### Using LOS Checkpoints for REF

When a LOS checkpoint is passed to REF with `--pretrain-path`, REF loads the compatible LOS propagation weights and imports the expanded LOS height map `obs_map`.

REF does **not** directly copy the LOS `block_id_map`. Instead, REF keeps the `block_layout` selected by the REF command, for example `--block-layout simple4`, and re-aggregates the imported `obs_map` into REF's own blocks:

```text
LOS obs_map -> REF set_height_from_map(...) -> REF height_blocks/free_height_map
```

Therefore, the LOS and REF block IDs do not need to be identical. The important requirements are:

```text
1. The imported LOS obs_map has the same spatial size as the REF map, e.g., 64 x 64.
2. The LOS and REF maps use the same grid/city-map coordinate convention.
```

By default, REF training sets block heights to the maximum value after importing the LOS map:

```text
set_block_height_to_max=True
```

This keeps the imported `free_height_map` but resets `height_blocks` to `1.0`. To preserve the block heights aggregated from the LOS `obs_map`, run:

```bash
python run.py ref-train --model-type dense_m --block-layout simple4 --pretrain-path NN_LOS/models/MIMO_Mnet_Dense_LOS_block_simple4_100.pth --no-set-block-height-to-max
```

## SCATTER Checkpoints

SCATTER training entry:

```bash
python run.py scatter-train --model-type dense_m --block-layout simple4 --block-checkpoint-path NN_REF/model_ref/MIMO_MTX_ref_m_block_plus_simple4_50.pth --epochs 501 --save-every 25
```

SCATTER evaluation entry:

```bash
python run.py scatter-perf --model-type dense_m --block-layout simple4 --block-checkpoint-path NN_REF/model_ref/MIMO_MTX_ref_m_block_plus_simple4_50.pth --scatter-checkpoint-path NN_SCATTER/model_ref/MIMO_Scatter_FV_500.pth
```

The scatter branch is a residual demo on top of the REF/FV output. The training script first checks for saved FV prediction files. If they do not exist, it exports them from the REF block checkpoint, then trains the residual scattering network.

Typical output directories:

```text
NN_SCATTER/model_ref/
NN_SCATTER/model_ref/scatter_data/
NN_SCATTER/model_ref/scatter_out/
```

`scatter_pretrain_path` is optional for continued scatter training. If the default scatter pretrained checkpoint is missing, the script prints a message and trains the scatter network from scratch.

For evaluation with `Perf_Scatter_FV_Block.py`, a scatter checkpoint is required. If it is missing, the script raises a clear error.

## Default Behavior for Missing Files

| File type | Behavior |
| --- | --- |
| Default LOS pretrain | Skipped when possible |
| Explicit LOS/REF path | File-not-found error |
| REF block checkpoint for SCATTER export | Required |
| Default scatter pretrain for continued training | Skipped if missing |
| Scatter checkpoint for evaluation | Required |
| Intercept-condition `.npy` caches | Generated automatically if missing |

## Large Checkpoint Files

Checkpoint files are ignored by `.gitignore`:

```text
*.pth
*.pt
*.ckpt
models/
model_los/
model_ref/
```

For public release, place trained checkpoints in a release asset or external storage and document the download link here.
