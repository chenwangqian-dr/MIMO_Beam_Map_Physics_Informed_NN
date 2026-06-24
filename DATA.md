# Data

## Main Dataset

The main dataset used by the REF and SCATTER branches is:

```text
DataSet/Data_MIMO_MTX_S1.mat
```

Each branch expects this dataset under its own working directory, for example:

```text
NN_REF/DataSet/Data_MIMO_MTX_S1.mat
NN_SCATTER/DataSet/Data_MIMO_MTX_S1.mat
```

Run the scripts from the branch directory unless you customize the `data_path` argument.

`Data_MIMO_MTX_S1.mat` contains:

```text
CityMap_Mask        binary city/building mask, shape [64, 64]
RadioMap_Beam_All   radio/beam samples, shape [N, 13]
```

`RadioMap_Beam_All` uses the following column layout in Python 0-based indexing:

| Column | Meaning |
| --- | --- |
| `0` | RX x coordinate |
| `1` | RX y coordinate |
| `2` | RX height/z coordinate |
| `3` | TX x coordinate |
| `4` | TX y coordinate |
| `5` | TX height/z coordinate |
| `6` | TX-RX distance |
| `7` | RSS/gain target value |
| `8` | beam center angle, in radians |
| `9` | beam index |
| `10` | beamwidth used by the current scripts |
| `11` | secondary beamwidth kept for data compatibility; not used by the current training scripts |
| `12` | TX index |

The dataset stores coordinates in the original grid/physical scale. The loaders normalize the location columns internally:

```text
x/y columns: value / 10 - 1
z columns:   value / 50
```

The distance, RSS/gain, angle, beam index, beamwidth, and TX index columns are used as stored. If reading the matrix in MATLAB, add 1 to the column numbers listed above.

The LOS branch can use:

```text
DataSet/Data_MIMO_MTX_LOS.mat
```

This is an auxiliary environment-independent LOS dataset. It is used to help train the LOS propagation branch and does not define the target city/environment used for reconstruction. In REF training, it can provide additional LOS-only supervision while keeping the environment parameters frozen for that auxiliary update.

## Preprocessed Intercept Conditions

REF and SCATTER use intercept-condition matrices such as:

```text
data_pre/InterceptCon1_*.npy
data_pre/InterceptCon2_*.npy
```

These files are preprocessing caches. If they are missing, the open-source version will generate them automatically with `gen_intercept_cond_with_loc(...)`, save them to `data_pre/`, and reuse them next time.

First-time generation can take some time and may create large `.npy` files.

## What Not to Commit

The following files are usually large and are ignored by `.gitignore`:

```text
DataSet/
data_pre/
*.mat
*.npy
```

If you want to distribute datasets or preprocessed caches, use a separate release asset, Zenodo, Google Drive, or Git LFS rather than committing them directly to the repository.
