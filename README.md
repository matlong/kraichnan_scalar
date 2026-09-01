# Kraichnan scalar

This repository contains the numerical code and analysis notebooks accompanying the paper *Simulating passive scalar advection in rough Kraichnan flows*, available on [arXiv:2608.29321](https://arxiv.org/abs/2608.29321).

The project provides a GPU-accelerated PyTorch implementation of passive-scalar advection by two-dimensional Kraichnan random flows, together with the post-processing and analysis used in the paper.

## Repository structure

```text
kraichnan_scalar/
├── simulation/     # Simulation and post-processing code
├── notebooks/      # Analysis notebooks used to reproduce the figures
├── README.md
├── LICENSE
└── CITATION.cff
```

### Simulation

The [`simulation/`](simulation/) directory contains the PyTorch pseudo-spectral solver, the production simulation driver, and scripts for computing scalar and velocity statistics.

See [`simulation/README.md`](simulation/README.md) for installation, usage, output files, and GPU/SLURM instructions.

### Notebooks

The [`notebooks/`](notebooks/) directory contains the analysis notebooks used to reproduce the figures presented in the paper from the processed simulation data.

See [`notebooks/README.md`](notebooks/README.md) for details.

## Data

The raw and processed numerical data used for the paper are not included in this GitHub repository. They are archived separately on Zenodo: [doi:10.5281/zenodo.22145071](https://doi.org/10.5281/zenodo.22145071)

## Citation

If you use this code or the associated data, please cite the paper and the archived software/data release. Citation metadata is provided in `CITATION.cff`.

## License

See the `LICENSE` file for licensing information.

## Contact

Long Li

Institut de Physique de Nice (INPHYNI), Université Côte d'Azur, CNRS, France

long.li@inria.fr · Long.LI@univ-cotedazur.fr
