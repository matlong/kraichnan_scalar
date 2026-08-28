import torch
import numpy as np
import os
from math import pi
from scalar_solver import ScalarBM2D

torch.backends.cudnn.deterministic = True

# Setup model
param = {
    'Lx': 2*pi, # x length
    'Ly': 2*pi, # y length
    'nx': 1024, # x-grid points
    'ny': 1024, # y-grid points
    'n_ens': 1, # ensemble size
    'alpha': 0.5, # spatial Holder exponent in (0,1), also denoted as h
    'rho': 0, # compressibility in [0,1] (0 for incompressible flow)
    'D0': 1, # global variance [m^2/s] of random flow
    'C_eta': 4, # smoothing factor for random flow: l_eta = C_eta * dx
    'epsilon': 1, # forcing amplitude
    'C_kappa': 1, # diffusivity multiplier
    'Lf': pi, # large-scale forcing length
    'dt': 1e-5, # timestep
    'scheme': 'RK4', # time stepping: 'Heun', 'exp_Heun', 'SSPRK3', 'RK4', 'exp_RK4'
    'dealias_type': '2/3', # dealiasing method: '2/3' or 'exp'
    'device': 'cuda', # 'cpu' or 'cuda'
}
solver = ScalarBM2D(param)

# Setup control param
t = 0 # init. time
t_final = 100 # final time
n_steps = int(t_final/solver.dt)+1 
n_steps_save = 0 # put the last snapshot number if restart run
freq_save = n_steps//1000
freq_plot = 0
freq_log = 1000
freq_checknan = 1000 
base_dir='results'
monitor_perfs = False

# Init. output
if freq_save > 0:
    import os
    outdir = os.path.join(
            base_dir, 
            f'{solver.nx}x{solver.ny}/alpha_{solver.alpha}/Ck_{solver.C_kappa:.1f}'
            )
    os.makedirs(outdir) if not os.path.isdir(outdir) else None
    
    # Save initial condition
    if n_steps_save > 0:
        # Read restart file
        restart_file = os.path.join(outdir, f'theta_{n_steps_save}.npz')
        data = np.load(restart_file)
        t = float(data['t'])
        theta = torch.from_numpy(data['theta']).to(solver.device).type(torch.float64)
        solver.theta_hat = torch.fft.rfft2(theta, **solver.rfft_kwargs)
        data.close()
        t_rest = t_final - t
        n_steps = int(t_rest/solver.dt)+1
        freq_save = n_steps//int(t_rest*10)
    else:
        # Save param & initial condition
        filename = os.path.join(outdir, 'param.pth')
        torch.save(param, filename)
        filename = os.path.join(outdir, f'theta_{n_steps_save}.npz')
        np.savez(
                filename, t=t,
                theta=torch.fft.irfft2(solver.theta_hat, **solver.irfft_kwargs).cpu().numpy()
                )
    n_steps_save += 1

# Init. figures
if freq_plot > 0:
    import matplotlib.pyplot as plt
    import cmcrameri.cm as cmc
    plt.ion()
    
    # Scalar snapshot
    fig_snap, ax_snap = plt.subplots(constrained_layout=True, figsize=(5,5))
    snap_kwargs = {
            'cmap': cmc.berlin, 
            'vmin': -1, 
            'vmax': 1,
            'origin': 'lower', 
            'animated': True 
            }
    tit_snap = ax_snap.set_title(f'Scalar snapshot ($t = {t:.2f}$)')
    ax_snap.axis('off')
    plt.pause(0.01)
    
    # Scalar spectrum
    solver.setup_isotropic_spectrum()
    kr = solver.kr.cpu().numpy()
    ispec_ref = solver.kr**(solver.xi-3)
    line_spec = None

    fig_spec, ax_spec = plt.subplots(tight_layout=True, figsize=(6,4))
    tit_spec = ax_spec.set_title(f'Compensated scalar spectrum ($t = {t:.2f}$)')
    ax_spec.set(xlabel='$k$', ylabel=r'$E_\theta(k) / k^{\xi-3}$', ylim=(1e-4,1e-1))
    ax_spec.grid(which='both', axis='both')
    plt.pause(0.01)

if monitor_perfs:
    from time import time as cputime
    torch.set_num_threads(1)
    n_points = solver.nx * solver.ny
    mperf = 0
    n_warmup = 10
    for _ in range(n_warmup):
        solver.step()

# Time-stepping
for n in range(1, n_steps+1):
    
    walltime0 = cputime() if monitor_perfs else 0.
    
    solver.step()

    if monitor_perfs:
        walltime = cputime()
        perf = (walltime - walltime0) / n_points
        mperf += perf
        print(f"\rkt={n:4} time={t:.2f} perf={perf:.2e} ({mperf/n:.2e}) s", end="")
    
    t += solver.dt

    if n % freq_checknan == 0:
        if torch.isnan(abs(solver.theta_hat)).any() or abs(solver.theta_hat).max() > 1e4:
            raise ValueError(f'Stopping, blow-up at iteration {n}.')

    if freq_plot > 0 and n % freq_plot == 0:
        # Scalar snapshot
        tit_snap.set_text(f'Normalized scalar snapshot ($t = {t:.2f}$)')
        theta = torch.fft.irfft2(solver.theta_hat[0], **solver.irfft_kwargs).cpu().numpy()
        theta /= abs(theta).max()
        ax_snap.imshow(theta, **snap_kwargs)
        plt.pause(0.01)
        
        # Scalar spectrum
        tit_spec.set_text(f'Compensated scalar spectrum ($t = {t:.2f}$)')
        ispec = solver.compute_isotropic_spectrum(solver.theta_hat).mean(dim=0) / ispec_ref
        ispec /= ispec.sum() * solver.dkr 
        if line_spec is None:
            line_spec, = ax_spec.loglog(kr, ispec.cpu().numpy())
        else:
            line_spec.set_ydata(ispec.cpu().numpy())        
        fig_spec.canvas.draw()
        fig_spec.canvas.flush_events()
        plt.pause(0.01)

    if freq_log > 0 and n % freq_log == 0:
        theta_mean = (solver.theta_hat[:,0,0]).real.mean().cpu().numpy()
        theta_norm = (abs(solver.theta_hat)**2 * solver.mask_int).sum(dim=(-2,-1)).mean().sqrt().cpu().numpy()
        log_str = f'{n=:06d}, t={t:.3f}, mean(theta)={theta_mean:+.2E}, RMS(theta)={theta_norm:.2E}.'
        print(log_str)

    if freq_save > 0 and n % freq_save == 0:
        filename = os.path.join(outdir, f'theta_{n_steps_save}.npz')
        np.savez(
                filename, t=t, 
                theta=torch.fft.irfft2(solver.theta_hat, **solver.irfft_kwargs).cpu().numpy()
                )
        n_steps_save += 1
