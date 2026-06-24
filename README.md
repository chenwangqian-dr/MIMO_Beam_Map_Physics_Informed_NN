# Physics-Informed Neural Networks for MIMO Beam Map and Environment Reconstruction

This repository accompanies the arXiv paper:

**Physics-Informed Neural Networks for MIMO Beam Map and Environment Reconstruction**  
arXiv: [2510.21238](https://arxiv.org/abs/2510.21238)

The code is organized as a three-stage physics-informed neural network pipeline for MIMO radio/beam map reconstruction:

1. **LOS** learns the line-of-sight propagation and environment height map.
2. **REF** initializes from the LOS model and adds a reflection branch with block-based height/orientation parameters.
3. **SCATTER** provides a simple residual scattering demo built on top of the REF/FV prediction. In this release, scatter is trained as an additional residual effect after REF; joint REF+SCATTER training can further improve the final performance.

## Repository Layout

```text
MIMO_Beam_Map_Physics_Informed_NN/
  NN_LOS/       LOS pretraining branch
  NN_REF/       reflection/FV block branch
  NN_SCATTER/   residual scattering branch
```

## Branch Entry Files

| Branch | Train | Evaluate |
| --- | --- | --- |
| LOS | `NN_LOS/TrainModel_LOS_Block.py` | `NN_LOS/Perf_Los_Block.py` |
| REF | `NN_REF/TrainModel_FV_Block_Plus.py` | `NN_REF/Perf_FV_Block.py` |
| SCATTER | `NN_SCATTER/TrainModel_Scatter_FV_Block.py` | `NN_SCATTER/Perf_Scatter_FV_Block.py` |

These files can be run through the unified `run.py` wrapper shown below, or imported directly from Python when you want to customize function arguments.

- `NN_LOS/TrainModel_LOS_Block.py`: trains the LOS block model and learns the LOS propagation/environment height parameters.
- `NN_LOS/Perf_Los_Block.py`: evaluates a trained LOS block checkpoint and reports RSS/radio-map errors, including clipped-error metrics.
- `NN_REF/TrainModel_FV_Block_Plus.py`: trains the REF `block_plus` model. It can initialize from a LOS checkpoint, adds the reflection/FV branch, and learns block height/orientation parameters.
- `NN_REF/Perf_FV_Block.py`: evaluates the trained REF checkpoint and saves predicted radio maps, error metrics, height maps, and orientation maps.
- `NN_SCATTER/TrainModel_Scatter_FV_Block.py`: checks/exports REF/FV train-test predictions first, then trains the residual scattering network on the exported data.
- `NN_SCATTER/Perf_Scatter_FV_Block.py`: evaluates the final REF+SCATTER prediction and reports both normal and clipped error metrics.

Supporting files such as `DealDataSet*.py` define dataset loading/preprocessing, while `Model*.py` files define the neural network modules used by the corresponding branch.

## Data

The main dataset is:

```text
DataSet/Data_MIMO_MTX_S1.mat
```

`Data_MIMO_MTX_LOS.mat` is an auxiliary environment-independent LOS dataset. It is used to help train the LOS propagation branch, rather than to define the target reconstruction environment.

Large generated files are intentionally not required to be committed to Git:

- `DataSet/*.mat`: source datasets
- `data_pre/InterceptCon*.npy`: generated intercept-condition caches
- `model_los/`, `model_ref/`, `models/`: checkpoints and model outputs

See [DATA.md](DATA.md) for details.

## Quick Start

Run the pipeline from the repository root with the unified argparse entry point:

```bash
python run.py --help
python run.py ref-train --help
```

The CLI switches into the correct branch directory before calling the selected training/evaluation function. User-provided paths are resolved relative to the directory where `run.py` is launched, so cross-branch checkpoints can be passed naturally, for example `NN_LOS/models/...` or `NN_REF/model_ref/...`.

Recommended default model setting:

```text
model_type='dense_m'
block_layout='simple4'
```

`dense_m` is the default MIMO/dense model used by the provided scripts. `simple4` is the compact four-block environment parameterization. The original nine-block layout is also available with `block_layout='manual9'`.

### 1. Train LOS Model

```bash
python run.py los-train --model-type dense_m --block-layout simple4 --epochs 101 --save-every 10
```

Evaluate:

```bash
python run.py los-perf --model-type dense_m --block-layout simple4 --block-checkpoint-path NN_LOS/models/MIMO_Mnet_Dense_LOS_block_simple4_100.pth
```

The LOS checkpoint can be used as the pretrained model for REF.

### 2. Train REF Block-Plus Model

```bash
python run.py ref-train --model-type dense_m --block-layout simple4 --pretrain-path NN_LOS/models/MIMO_Mnet_Dense_LOS_block_simple4_100.pth --epochs 51 --save-every 2
```

Evaluate:

```bash
python run.py ref-perf --model-type dense_m --block-layout simple4 --block-checkpoint-path NN_REF/model_ref/MIMO_MTX_ref_m_block_plus_simple4_50.pth
```

REF adds the reflection branch on top of LOS and learns block-based environment parameters, including reflector orientation and height.

### 3. Export FV Predictions and Train SCATTER

```bash
python run.py scatter-train --model-type dense_m --block-layout simple4 --block-checkpoint-path NN_REF/model_ref/MIMO_MTX_ref_m_block_plus_simple4_50.pth --epochs 501 --save-every 25
```

This script first checks whether exported REF/FV prediction files for the scatter branch already exist. If not, it exports train/test FV predictions, then trains the residual scattering network.

### 4. Run SCATTER Evaluation

```bash
python run.py scatter-perf --model-type dense_m --block-layout simple4 --block-checkpoint-path NN_REF/model_ref/MIMO_MTX_ref_m_block_plus_simple4_50.pth --scatter-checkpoint-path NN_SCATTER/model_ref/MIMO_Scatter_FV_500.pth
```

The perf script reports the final RSS prediction error and clipped error metrics, and saves radio-map style outputs.

## Important Parameters

| Parameter | Used in | Meaning |
| --- | --- | --- |
| `model_type` | LOS, REF, SCATTER export/perf | `'dense_m'` is the recommended/default MIMO model; `'dense'` is the alternative dense model. |
| `block_layout` | LOS, REF, SCATTER export/perf | `'simple4'` is the compact four-block setup; `'manual9'` keeps the original nine-block setup. |
| `data_path` | all branches | Main dataset path, usually `DataSet/Data_MIMO_MTX_S1.mat`. |
| `los_data_path` | LOS, REF | Auxiliary environment-independent LOS dataset path, usually `DataSet/Data_MIMO_MTX_LOS.mat`. |
| `pretrain_path` | LOS, REF, SCATTER export | For REF, this points to the LOS checkpoint used to initialize the propagation branch. |
| `height_pretrain_path` | REF, SCATTER export/perf | Optional LOS checkpoint used only to initialize the environment height map. |
| `block_checkpoint_path` | LOS perf, REF perf, SCATTER export/perf | Checkpoint path for the trained block model. SCATTER needs a REF block checkpoint to export FV predictions. |
| `scatter_pretrain_path` | SCATTER train | Optional scatter checkpoint for continued scatter training. |
| `scatter_checkpoint_path` | SCATTER perf | Scatter checkpoint used for final evaluation. |
| `--no-set-block-height-to-max` | REF train CLI | Keep the LOS-imported block heights. By default REF training sets block heights to the maximum value and keeps only `free_height_map` from the imported LOS height map. |
| `epochs`, `batch_size`, `save_every` | training scripts | Main runtime and checkpoint-frequency controls. |

When a LOS block checkpoint is passed to REF with `--pretrain-path`, the checkpoint's expanded `obs_map` is used to initialize the REF height map. REF does not copy the LOS `block_id_map` directly; it keeps the REF `block_layout` selected by `--block-layout` and aggregates the imported `obs_map` into that layout. This makes it safe to initialize a `simple4` REF model from either a `simple4` or compatible LOS block checkpoint.

## Checkpoints

Default pretrained checkpoint paths are treated conservatively:

- Missing default LOS checkpoints are skipped when possible.
- A REF block checkpoint is required before exporting FV predictions for SCATTER.
- A SCATTER checkpoint is optional for continued training, but required for SCATTER-only evaluation.

See [CHECKPOINTS.md](CHECKPOINTS.md) for the expected files and fallback behavior.

## Preprocessing Notes

The REF and SCATTER branches use intercept-condition matrices. If the corresponding `InterceptCon*.npy` files are not found, the code generates them automatically from the dataset and saves them for reuse. This first-time preprocessing can take some time and may create large files.

## Requirements

The code was developed with PyTorch and common scientific Python packages. Install the minimal dependencies with:

```bash
pip install -r requirements.txt
```

The dependency list is:

```text
torch
numpy
scipy
matplotlib
```

CUDA is recommended for training. CPU execution is possible for small checks but may be slow.

For CUDA-specific PyTorch wheels, follow the installation command recommended by the official PyTorch selector for your CUDA version.

## License

This project is released under the MIT License. See [LICENSE](LICENSE).

## Citation

If you use this code, please cite the accompanying paper:

```bibtex
@misc{chen2025physicsinformed,
  title         = {Physics-Informed Neural Networks for MIMO Beam Map and Environment Reconstruction},
  author        = {Chen, Wangqian and Chen, Junting and Cui, Shuguang},
  year          = {2025},
  eprint        = {2510.21238},
  archivePrefix = {arXiv},
  primaryClass  = {eess.SY},
  doi           = {10.48550/arXiv.2510.21238},
  url           = {https://arxiv.org/abs/2510.21238}
}
```

The same citation metadata is also provided in [CITATION.cff](CITATION.cff).
