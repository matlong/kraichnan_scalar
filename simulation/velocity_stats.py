import torch
import numpy as np
import os
import argparse
from scalar_solver import ScalarBM2D

# ---------------- Parameters ----------------

parser = argparse.ArgumentParser(
    description="Compute velocity statistics from a simulation run."
)
parser.add_argument(
    "run_dir",
    help="Path to the simulation run directory",
)
args = parser.parse_args()
run_dir = args.run_dir

param = torch.load(os.path.join(run_dir, 'param.pth'))
nsteps = 10000 # sample numbers to compute the iterative mean of flow spectra

# --- Initializations ---
solver = ScalarBM2D(param)
solver.setup_isotropic_spectrum()
spec_sum = torch.zeros(len(solver.kr), **solver.farr_kwargs)

# --- Time iterations ---
for n in range(nsteps):
    print(n)

    # Sample flow
    du, dv = solver.sample_random_flow() # [m]

    # Compute spectra
    du_hat = torch.fft.rfft2(du, **solver.rfft_kwargs)
    dv_hat = torch.fft.rfft2(dv, **solver.rfft_kwargs)
    spec_sum += solver.compute_isotropic_spectrum(du_hat, dv_hat).mean(dim=0) / solver.dt 

# --- Outputs ---
filename = os.path.join(run_dir, 'uv_stat.npz')
np.savez(
        filename, 
        u = (du[0] / solver.dt).cpu().numpy(), 
        v = (dv[0] / solver.dt).cpu().numpy(), 
        kr = solver.kr.cpu().numpy(),
        spec = spec_sum.cpu().numpy() / nsteps
        )
print(f"  → Saved velocity statistics to: {filename}")
