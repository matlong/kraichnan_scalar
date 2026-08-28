import torch
import numpy as np
import os
import glob
import argparse

# ---------------- Parameters ----------------

parser = argparse.ArgumentParser(
    description="Compute global statistics from a simulation run."
)
parser.add_argument(
    "run_dir",
    help="Path to the simulation run directory",
)
args = parser.parse_args()
run_dir = args.run_dir

param = torch.load(os.path.join(run_dir, "param.pth"))
epsilon = param["epsilon"]
nx, ny = param["nx"], param["ny"]

# GPU settings
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
arr_kwargs = {"dtype": torch.float64, "device": device}
print(f"\nUsing device: {device}\n")

# Wavenumbers
dx, dy = 2*np.pi/nx, 2*np.pi/ny
ky = 2 * torch.pi * torch.fft.fftfreq(ny, d=dy, **arr_kwargs)
kx = 2 * torch.pi * torch.fft.rfftfreq(nx, d=dx, **arr_kwargs)
kx, ky = torch.meshgrid(kx, ky, indexing="xy")

print(f"\n==============================")
print(f" Processing run: {run_dir}")
print(f"==============================")

# List all snapshots and sort numerically
files = sorted(
    glob.glob(os.path.join(run_dir, "theta_*.npz")),
    key=lambda f: int(os.path.basename(f).split("_")[1].split(".")[0])
)
nt = len(files)    
print(f"  → Found {nt} snapshots.")

# ------ Loop over snapshots ------
t_list = []
rms_list = []
diss_list = []
for i, file_path in enumerate(files):
    fname = os.path.basename(file_path)
    print(f"   [{i+1}/{nt}]  {fname}")

    data = np.load(file_path)
    t_list.append(float(data["t"]))
    theta = torch.tensor(data["theta"], **arr_kwargs)
    data.close()

    # Compute RMS
    rms_val = (theta**2).mean().sqrt()
    rms_list.append(rms_val.cpu().numpy())
    
    # Compute dissipation
    theta_hat = torch.fft.rfft2(theta)
    dx_theta = torch.fft.irfft2(1j*kx * theta_hat)
    dy_theta = torch.fft.irfft2(1j*ky * theta_hat)
    diss_val = epsilon * (dx_theta**2).mean() + (dy_theta**2).mean()
    diss_list.append(diss_val.cpu().numpy())
    
    del theta, theta_hat, dx_theta, dy_theta

# ------ Save results ------
output_file = os.path.join(run_dir, "trms.npz")
if os.path.exists(output_file):
    os.remove(output_file)
np.savez(output_file,
         t=np.array(t_list),
         rms=np.array(rms_list),
         diss=np.array(diss_list)
         )
print(f"  → Saved global statistics to: {output_file}")

