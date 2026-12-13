# Simulation

This directory contains the numerical solver, production driver, post-processing scripts, and computing-environment information used for the simulations in *Simulating passive scalar advection in rough Kraichnan flows*.

## Environment

Create the PyTorch-GPU environment with

```bash
conda env create -f torch_gpu.yml
conda activate torch_gpu
```

The environment contains the Python, PyTorch/CUDA, NumPy, and related dependencies required by the simulation and analysis scripts.

* Tested with GPUs Tesla V100, A100, and H100.

## Files

### `scalar_solver.py`

Core PyTorch pseudo-spectral solver.

The main class, `ScalarBM2D`, simulates a passive scalar advected by a two-dimensional Kraichnan random flow that is white in time. Spatial derivatives are evaluated spectrally and the nonlinear advection term is evaluated in physical space. The solver includes spectral dealiasing/filtering, stochastic scalar forcing, molecular diffusion, and several Runge--Kutta time-integration schemes.

The file also contains `ScalarOU2D`, a time-regularized extension based on an Ornstein--Uhlenbeck velocity process.

### `run_scalar_bm2d.py`

Production driver for `ScalarBM2D`.

Physical and numerical parameters are defined in the `param` dictionary near the beginning of the script. The script initializes the solver, advances the scalar field, and periodically saves snapshots.

A run produces a directory containing

```text
param.pth
theta_0.npz
theta_1.npz
...
```

where `param.pth` stores the simulation parameters and each `theta_*.npz` file contains the simulation time and scalar field.

### `global_stats.py`

Computes global scalar statistics from the saved snapshots.

Usage:

```bash
python global_stats.py <run_dir>
```

The results are written to `trms.npz`.

### `scalar_stats.py`

Computes the scalar statistics used in the analysis, including structure functions, probability density functions, scalar-increment PDFs, and the angle-averaged scalar spectrum.

Usage:

```bash
python scalar_stats.py <run_dir>
```

The processed statistics are written to `diag.npz`.

The script can run on a CPU, a single GPU, or multiple GPUs under SLURM.

### `velocity_stats.py`

Generates independent realizations of the prescribed Kraichnan flow and estimates its angle-averaged spectrum.

Usage:

```bash
python velocity_stats.py <run_dir>
```

The results are written to `uv_stat.npz`.

### `scalar_stats.slurm`

Example SLURM script for running `scalar_stats.py` in parallel on multiple GPUs. Cluster-specific paths, allocation information, GPU type, and resource requests should be modified before use.

### `torch_gpu.yml`

Conda environment used for GPU simulations and post-processing.

## Running a simulation

First edit the `param` dictionary in `run_scalar_bm2d.py` to select the resolution, roughness exponent, diffusivity, time-stepping method, output path, and other numerical parameters.

Then run

```bash
python run_scalar_bm2d.py
```

The scalar snapshots and `param.pth` are saved in the output directory specified by the driver.

## Post-processing

For a simulation stored in `<run_dir>`, the main post-processing commands are

```bash
python global_stats.py <run_dir>
python scalar_stats.py <run_dir>
python velocity_stats.py <run_dir>
```

For multi-GPU scalar post-processing on a SLURM cluster, adapt `scalar_stats.slurm` to the local system and submit it with

```bash
sbatch scalar_stats.slurm
```

The resulting processed files (`trms.npz`, `diag.npz`, and `uv_stat.npz`) provide the inputs used by the analysis notebooks.

## Data workflow

Raw scalar snapshots can be large and are therefore not distributed through the GitHub repository. The processed data used to reproduce the analyses and figures in the paper will be archived separately on Zenodo.

## Updates

Changes with respect to the previous version in `../v1/simulation/`.

### `scalar_solver.py`

The 2/3 dealiasing mask is now applied to the prescribed velocity spectrum and to
the random-forcing kernel, in both `ScalarBM2D` and `ScalarOU2D`. Previously the
mask was applied to the advection term only, so that the velocity and forcing
fields retained modes above `N/3`. All fields entering the time stepping are now
band-limited to `|k| <= N/3`.

### `scalar_stats.py`

* **Structure functions.** The lags are now logarithmically spaced integers,
  `n_per_decade = 32` per decade up to `min(nx, ny)/2`, instead of every integer
  lag. They are stored as `d_list` together with `l_list`.
* **Isotropy.** Increments are taken along both grid directions and averaged. The
  two directions are also stored separately, as `SF_theta_x` and `SF_theta_y`.
* **Per-snapshot statistics.** The structure functions are no longer accumulated in
  place. They are kept snapshot by snapshot in `SF_snap`, together with `t_snap`
  and `idx_snap`, which allows the statistical uncertainty of the fitted exponents
  to be estimated by a block bootstrap over the time record.
* **PDFs.** The probability density functions of the scalar gradient and of the
  scalar Laplacian are no longer computed, and the range of the scalar PDF is
  widened to 30 RMS. The increment PDFs are unchanged.

The other files (`run_scalar_bm2d.py`, `global_stats.py`, `velocity_stats.py`,
`scalar_stats.slurm`, `torch_gpu.yml`) are unchanged.
