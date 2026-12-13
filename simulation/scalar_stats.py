import torch
import numpy as np
import os
from glob import glob
import argparse
import time

# ---------------- Parameters ----------------
parser = argparse.ArgumentParser(
    description="Compute scalar statistics from simulation snapshots."
)
parser.add_argument(
    "run_dir",
    help="Path to the simulation run directory",
)
args = parser.parse_args()
run_dir = args.run_dir

start_idx = 200 # starting snapshot index
end_idx = None # ending snapshot index
p_list = np.arange(1, 9) # list of structure function orders
n_per_decade = 32 # log-spaced lags per decade for structure functions
r_list = 2**np.arange(1, 7) # list of scalar increments
n_bins = 200 # number of bins for PDFs
theta_min, theta_max = -30., 30. # range for PDFs of scalar
dtheta_min, dtheta_max = -30., 30. # range for PDFs of scalar increments

# ---------------- GPU assignment ----------------
gpu_id = int(os.environ.get("SLURM_LOCALID", 0))
n_gpus = int(os.environ.get("SLURM_NTASKS", 1))

if torch.cuda.is_available():
    device = torch.device(f"cuda:{gpu_id}")
    torch.cuda.set_device(device)
    print(f"[GPU {gpu_id}] Using device {device}, total GPUs = {n_gpus}", flush=True)
else:
    device = torch.device("cpu")
    print(f"Using device {device}")

arr_kwargs = dict(dtype=torch.float64, device=device)

# ---------------- Load param.pth ----------------
param = torch.load(os.path.join(run_dir, "param.pth"))
n_ens = param["n_ens"]
nx, ny = param["nx"], param["ny"]
Lx, Ly = param["Lx"], param["Ly"]
dx, dy = Lx / nx, Ly / ny

# ---------------- Structure function increments ----------------
# Log-spaced integer lags (duplicates from rounding removed, so all small lags are kept)
d_max = min(nx, ny) // 2
d_array = np.unique(np.round(np.logspace(0, np.log10(d_max),
                    int(n_per_decade*np.log10(d_max)) + 1)).astype(int))
l_list = d_array * dx # assumes dx == dy (isotropic grid)
n_lags = len(d_array)
n_p, n_r = len(p_list), len(r_list)

# ---------------- Wavenumbers ----------------
ky = 2 * torch.pi * torch.fft.fftfreq(ny, d=dy, **arr_kwargs)
kx = 2 * torch.pi * torch.fft.rfftfreq(nx, d=dx, **arr_kwargs)
dkx, dky = kx[1] - kx[0], ky[1] - ky[0]
kmax = min(abs(kx).max(), abs(ky).max())
kx, ky = torch.meshgrid(kx, ky, indexing="xy")
k = (kx**2 + ky**2).sqrt()

# ---------------- Isotropic wavenumbers ----------------
dkr = (dkx**2 + dky**2)**(1/2) # radical spacing
kr = torch.arange(0, kmax, dkr, **arr_kwargs) # left border of bins
kr_bin = torch.cat((kr[:]+dkr, kr[-1:]+2*dkr)) # create binning for spectrums
ind_kr = torch.bucketize(k, kr_bin, right=True).flatten()
filt_bin = (ind_kr < kr.shape[0]) & (ind_kr >= 0) # keep only numerical freq.
kr = (kr + dkr/2).cpu().numpy() # convert left border of the bin to center
n_kr = len(kr)
mask_int = torch.ones_like(k) # spectral integration mask
mask_int[...,1:-1] *= 2. # double-count interior kx due to rfft2

# ---------------- Collect files ----------------
all_files = sorted(
    glob(os.path.join(run_dir, "theta_*.npz")),
    key=lambda f: int(os.path.basename(f).split("_")[1].split(".")[0])
)
snapshot_indices = [int(os.path.basename(f).split("_")[1].split(".")[0]) for f in all_files]
if not end_idx:
    end_idx = max(snapshot_indices)
files = [f for f, idx in zip(all_files, snapshot_indices) if start_idx <= idx <= end_idx]
files_local = files[gpu_id::n_gpus]

print(f"[GPU {gpu_id}] Processing {len(files_local)} snapshots", flush=True)

# ---------------- Initialize accumulators ----------------
p_t = torch.tensor(p_list, **arr_kwargs).view(-1, 1, 1, 1) # orders, broadcast over (n_ens,ny,nx)
SF_snap = [] # per-snapshot SF, shape (2, n_p, n_lags): direction (x,y), order, lag
t_snap, idx_snap = [], [] # time & index of each snapshot
PDF_theta_sum = torch.zeros(n_bins, **arr_kwargs)
PDF_dtheta_sum = torch.zeros((n_r, n_bins), **arr_kwargs)
spec_theta_sum = torch.zeros(n_kr, **arr_kwargs)
count = 0

# Remove old partial files
partial_file = os.path.join(run_dir, f"diag_gpu{gpu_id}.npz")
if os.path.exists(partial_file):
    os.remove(partial_file)

# ---------------- Process snapshots ----------------
for f in files_local:
    data = np.load(f)
    theta = torch.tensor(data["theta"], **arr_kwargs)
    t_snap.append(float(data["t"]))
    idx_snap.append(int(os.path.basename(f).split("_")[1].split(".")[0]))
    data.close()

    # Structure functions S_p(l) = <|theta(x+l) - theta(x)|^p>, along x and along y
    S_p = torch.zeros((2, n_p, n_lags), **arr_kwargs)
    for a, dim in enumerate((-1, -2)): # x, y
        for j, d in enumerate(d_array):
            inc = torch.abs(torch.roll(theta, shifts=-int(d), dims=dim) - theta) # computed once per lag
            S_p[a, :, j] = (inc.unsqueeze(0) ** p_t).mean(dim=(-3, -2, -1))
    SF_snap.append(S_p.cpu().numpy())

    # PDF of scalar
    val = theta / (theta**2).mean().sqrt()
    PDF_theta_sum += torch.histc(val, bins=n_bins, min=theta_min, max=theta_max)

    # PDF of scalar increments (along x)
    for i, r in enumerate(r_list):
        theta_shift = torch.roll(theta, shifts=-int(r), dims=-1)
        val = theta_shift - theta
        val /= (val**2).mean().sqrt()
        PDF_dtheta_sum[i] += torch.histc(val, bins=n_bins, min=dtheta_min, max=dtheta_max)

    # Spectrum of scalar
    theta_hat = torch.fft.rfft2(theta, norm='forward')
    spec2d = abs(theta_hat)**2 * mask_int
    spec1d = torch.zeros((n_ens, n_kr), **arr_kwargs)
    spec1d.index_add_(-1, ind_kr[...,filt_bin], spec2d.flatten(-2,-1)[...,filt_bin])
    spec_theta_sum += spec1d.mean(dim=0) / dkr # ensemble mean & spectral density

    count += 1
    del theta, theta_hat, val, inc, S_p, spec2d, spec1d

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

print(f"[GPU {gpu_id}] Finished, saving partial.", flush=True)

# ---------------- Save partial results ----------------
np.savez(
    partial_file,
    SF_snap=np.array(SF_snap).reshape(-1, 2, n_p, n_lags),
    t_snap=np.array(t_snap),
    idx_snap=np.array(idx_snap, dtype=int),
    PDF_theta=PDF_theta_sum.cpu().numpy(),
    PDF_dtheta=PDF_dtheta_sum.cpu().numpy(),
    spec_theta=spec_theta_sum.cpu().numpy(),
    kr=kr,
    count=count,
    p_list=p_list,
    r_list=r_list,
    l_list=l_list
)

# ---------------- Merge results (GPU0 only) ----------------
if gpu_id == 0:
    print("[GPU 0] Waiting for all GPU partial files...", flush=True)
    while True:
        partials = sorted(glob(os.path.join(run_dir, "diag_gpu*.npz")))
        if len(partials) == n_gpus:
            break
        time.sleep(5)

    print("[GPU 0] Merging results...", flush=True)

    SF_snap, t_snap, idx_snap = [], [], []
    PDF_theta = np.zeros(n_bins)
    PDF_dtheta = np.zeros((n_r, n_bins))
    spec_theta = np.zeros(n_kr)
    count_total = 0

    for pf in partials:
        part = np.load(pf)
        SF_snap.append(part["SF_snap"])
        t_snap.append(part["t_snap"])
        idx_snap.append(part["idx_snap"])
        PDF_theta += part["PDF_theta"]
        PDF_dtheta += part["PDF_dtheta"]
        spec_theta += part["spec_theta"]
        count_total += int(part["count"])
        part.close()

    # Per-snapshot structure functions, sorted in time (for block-bootstrap error bars)
    SF_snap = np.concatenate(SF_snap)
    t_snap = np.concatenate(t_snap)
    idx_snap = np.concatenate(idx_snap)
    order = np.argsort(idx_snap)
    SF_snap, t_snap, idx_snap = SF_snap[order], t_snap[order], idx_snap[order]

    # Normalizations
    SF_theta_x = SF_snap[:, 0].mean(axis=0) # (n_p, n_lags)
    SF_theta_y = SF_snap[:, 1].mean(axis=0)
    SF_theta = 0.5 * (SF_theta_x + SF_theta_y) # isotropic average
    SF_snap = SF_snap.mean(axis=1) # (n_snap, n_p, n_lags), x-y averaged per snapshot
    spec_theta /= count_total

    dbin = (theta_max - theta_min) / n_bins
    bins_theta = np.linspace(theta_min+dbin/2, theta_max-dbin/2, n_bins)
    PDF_theta /= (PDF_theta.sum() * dbin)

    dbin = (dtheta_max - dtheta_min) / n_bins
    bins_dtheta = np.linspace(dtheta_min+dbin/2, dtheta_max-dbin/2, n_bins)
    PDF_dtheta /= (PDF_dtheta.sum(axis=-1, keepdims=True) * dbin)

    # Outputs
    output_file = os.path.join(run_dir, "diag.npz")
    if os.path.exists(output_file):
        os.remove(output_file)

    np.savez(output_file,
        p_list=p_list, l_list=l_list, d_list=d_array, SF_theta=SF_theta,
        SF_theta_x=SF_theta_x, SF_theta_y=SF_theta_y,
        SF_snap=SF_snap, t_snap=t_snap, idx_snap=idx_snap,
        bins_theta=bins_theta, PDF_theta=PDF_theta,
        r_list=r_list, bins_dtheta=bins_dtheta, PDF_dtheta=PDF_dtheta,
        kr=kr, spec_theta=spec_theta
    )

    print("[GPU 0] Diagnostics merged and saved.", flush=True)
