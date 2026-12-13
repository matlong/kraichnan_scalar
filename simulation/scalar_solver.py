"""PyTorch implementation of scalar turbulence driven by random flows using pseudo spectral method.
Copyright 2026 Long Li, INPHYNI, CNRS & Univ. Cote d'azur.
"""

import torch
import numpy as np
from math import pi

class ScalarBM2D:
    """
    Passive scalar advection in 2D Kraichnan random flows 
    (Brownian in time & rough in space).
    """
    
    def __init__(self, param):

        self._parse_param(param)
        self._setup_grid()
        self._setup_kernels()
        self._setup_solver()
        self._init_states()
    
    def _parse_param(self, param):
        """Extract input & derived parameters."""
        # --- Bases ---
        self.nx, self.ny = param['nx'], param['ny']
        self.n_ens = param['n_ens']
        self.phys_shape = (self.n_ens, self.ny, self.nx) # physical space dim.
        self.spec_shape = (self.n_ens, self.ny, self.nx//2+1) # spectral space dim. (using rft2)
        self.Lx, self.Ly = param['Lx'], param['Ly']
        self.dx, self.dy = self.Lx/self.nx, self.Ly/self.ny
        self.dt = param['dt']
        self.sqrt_dt = self.dt**(1/2)

        # --- Physics ---
        self.alpha = param.get('alpha', 0.5)
        if not (0 <= self.alpha <= 1):
            raise ValueError("The spatial Holder exponent alpha must be in [0,1].")
        self.xi = 2*self.alpha 
        self.rho = param.get('rho', 0) 
        if not (0 <= self.rho <= 1):
            raise ValueError("The compressibility parameter rho must be in [0,1].")
        self.D0 = param.get('D0', 1) # total variance of random flow [m^2/s] 
        self.Lf = param.get('Lf', max(self.Lx,self.Ly)/2) # forcing scale
        self.kf = 2*pi / self.Lf 
        self.epsilon = param.get('epsilon',1) # forcing amplitude
        self.kmax = pi / max(self.dx, self.dy) # Nyquist cutoff 
        self.k_eta = 2/param.get('C_eta',2) * self.kmax # regularized maximal wavenumber
        self.C_kappa = param.get('C_kappa', 1) # global constant of diffusivity

        # --- Numerics ---
        self.dealias_type = param.get('dealias_type', '2/3')
        self.scheme = param.get('scheme', 'RK4')
        self.rfft_kwargs = {'norm': 'forward'} # normalized by 1/(ny*nx) due to intialized in spectral space
        self.irfft_kwargs = {'s': (self.ny, self.nx), 'norm': 'forward'} # keep physical shape & no normalization
        self.device = param.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
        self.farr_kwargs = {'dtype': torch.float64, 'device': self.device}
        self.carr_kwargs = {'dtype': torch.complex128, 'device': self.device}

    def _setup_grid(self):
        """Define spectral grid, wavenumbers & masks."""
        # --- 2D wavenumbers ---
        ky = 2*pi * torch.fft.fftfreq(self.ny, d=self.dy, **self.farr_kwargs)
        kx = 2*pi * torch.fft.rfftfreq(self.nx, d=self.dx, **self.farr_kwargs)
        self.kx, self.ky = torch.meshgrid(kx, ky, indexing='xy') # shape: (ny,nx//2+1)
        self.k = (self.kx**2 + self.ky**2).sqrt()

        # --- Dealiasing mask ---
        if self.dealias_type == '2/3':
            self.mask_dealias = (self.k < (2/3)*self.kmax) # Orszag 1971 J. Atmos. Sci.
        if self.dealias_type == 'exp':
            self.mask_dealias = torch.exp(-36*(self.k/self.kmax)**36) # Hou-Li 2007 JCP

        # --- Integration mask (in spectral space) ---
        self.mask_int = torch.ones_like(self.k)
        self.mask_int[...,1:-1] *= 2. # double-count interior kx due to rfft2

    def _setup_kernels(self):
        """Define spectral correlation kernels from Eq. (2.1) in Chaves et al. 2003 J. Stat. Phys."""

        # --- Random flow correlation ---
        kinv = torch.zeros_like(self.k)
        mask = self.k != 0.
        kinv[mask] = self.k[mask]**(-1)
        kx_over_k = self.kx * kinv
        ky_over_k = self.ky * kinv
        
        # Projector 
        self.sigma_xx = self.rho**(1/2) * kx_over_k**2 + (1-self.rho)**(1/2) * (1-kx_over_k**2)
        self.sigma_yy = self.rho**(1/2) * ky_over_k**2 + (1-self.rho)**(1/2) * (1-ky_over_k**2)
        self.sigma_xy = (self.rho**(1/2) - (1-self.rho)**(1/2)) * kx_over_k * ky_over_k

        # Imposed power spectrum
        spec = (self.k**2 + 1)**(-1-self.alpha) 
        spec *= torch.exp(-(self.k/self.k_eta)**2) # regularized at small scales  
        spec[self.k==0] = 0 # ensure zero mean
        if self.dealias_type == '2/3':
            spec *= self.mask_dealias
        self.sigma_xx *= spec.sqrt()
        self.sigma_yy *= spec.sqrt()
        self.sigma_xy *= spec.sqrt()
        
        # Normalization
        self.D1 = self.D0 / (abs(spec) * self.mask_int).sum() # m^(2-xi)/s
        self.sigma_xx *= self.D1.sqrt()
        self.sigma_yy *= self.D1.sqrt()
        self.sigma_xy *= self.D1.sqrt()
        # Check squared Frobenus norm of sigma (should be D0)
        #sigma_norm2 = ((self.sigma_xx**2 + self.sigma_yy**2 + 2*self.sigma_xy**2) * self.mask_int).sum()         
        #print(f'Squared norm of sigma = {sigma_norm2.cpu().numpy()}, {self.D0=}')

        # Diffusion coefficient
        self.kappa = self.C_kappa * self.D1 / self.k_eta**self.xi

        # --- Random forcing correlation ---
        self.sigma_f = torch.exp(-0.5*(self.k/self.kf)**2) # Gaussian kernel
        self.sigma_f[self.k==0] = 0. # zero mean
        if self.dealias_type == '2/3':
            self.sigma_f *= self.mask_dealias
        self.sigma_f *= (self.epsilon / (abs(self.sigma_f)**2 * self.mask_int).sum()).sqrt() # normalization

    def _setup_solver(self):
        """Define stepping operators for different schemes."""

        Ahat = -self.kappa * self.k**2 # spectral diffusion operator        
        if self.scheme in ('Heun', 'SSPRK3', 'RK4'):
            self.Ahat_dt = Ahat * self.dt 
        
        if self.scheme in ('exp_Heun', 'exp_RK4'):
            # Exponential intgrator at midpoint
            self.exp_int_mid = torch.exp(Ahat * self.dt/2)
            # SD of forcing integral
            mask = ((torch.exp(2*Ahat*self.dt) - 1) / (2*Ahat)).sqrt() / self.sqrt_dt
            mask[0,0] = 1. # limit when k=0
            self.sigma_f *= mask # SD of forcing -> SD of stochastic convolution
        if self.scheme == 'exp_Heun':
            self.exp_int = torch.exp(Ahat * self.dt)

        if self.scheme == 'Heun':
            self.step_func = self.step_Heun
        elif self.scheme == 'exp_Heun':
            self.step_func = self.step_exp_Heun
        elif self.scheme == 'SSPRK3':
            self.step_func = self.step_SSPRK3            
        elif self.scheme == 'RK4':
            self.step_func = self.step_RK4
        elif self.scheme == 'exp_RK4':
            self.step_func = self.step_exp_RK4
        else:
            raise ValueError("Unknown time stepping method")

    def _init_states(self):
        """Initialize states varaibles."""
        self.theta_hat = torch.zeros(self.spec_shape, **self.carr_kwargs) # passive scalar

    def sample_random_flow(self):
        """Generate the white-in-time & colored-in-space random flow in physical space."""
        rn = torch.randn(self.phys_shape, **self.farr_kwargs) # white noise
        dx_hat = self.sqrt_dt * torch.fft.rfft2(rn, norm='ortho') 
        dy_hat = self.sqrt_dt * torch.fft.rfft2(torch.randn_like(rn), norm='ortho')

        du_hat = self.sigma_xx * dx_hat + self.sigma_xy * dy_hat # correlated in space         
        dv_hat = self.sigma_xy * dx_hat + self.sigma_yy * dy_hat         

        du = torch.fft.irfft2(du_hat, **self.irfft_kwargs)
        dv = torch.fft.irfft2(dv_hat, **self.irfft_kwargs)

        return du, dv

    def sample_random_forc(self):
        """Generate the white-in-time & colored-in-space random forcing in spectral space."""
        dW = self.sqrt_dt * torch.randn(self.phys_shape, **self.farr_kwargs)
        df_hat = self.sigma_f * torch.fft.rfft2(dW, norm='ortho')
        
        return df_hat

    def compute_advection(self, theta_hat, u, v):
        """Compute the scalar advection by the random flow using pseudo-spectral method."""

        # --- Scalar gradient (spectral -> physical) ---
        dx_theta = torch.fft.irfft2(1j*self.kx * theta_hat, **self.irfft_kwargs)
        dy_theta = torch.fft.irfft2(1j*self.ky * theta_hat, **self.irfft_kwargs)

        # --- Scalar advection (physical -> spectral) ---
        dtheta_hat = -torch.fft.rfft2(u*dx_theta + v*dy_theta, **self.rfft_kwargs)

        # --- Dealiasing ---
        return dtheta_hat * self.mask_dealias

    def compute_advection_diffusion(self, theta_hat, du, dv):
        """Compute advection & diffusion of passive scalar."""

        return self.compute_advection(theta_hat, du, dv) + self.Ahat_dt * theta_hat

    def step_Heun(self):
        """Time stepping using Heun's method for Stratonovich integral."""

        # --- Sample random flow (frozen at one step) ---
        du, dv = self.sample_random_flow()

        # --- Predictor (at t_n) ---
        dt1_hat = self.compute_advection_diffusion(self.theta_hat, du, dv)

        # --- Corrector (at t_n+dt) ---
        dt2_hat = self.compute_advection_diffusion(self.theta_hat + dt1_hat, du, dv)
        self.theta_hat += (dt1_hat + dt2_hat)/2
        
        # --- Add Ito forcing ---
        self.theta_hat += self.sample_random_forc()

    def step_exp_Heun(self):
        """Time stepping using exponential Heun's method for Stratonovich integral."""

        # --- Sample random flow (frozen at one step) ---
        du, dv = self.sample_random_flow()

        # --- Predictor (at t_n) ---
        dt1_hat = self.compute_advection(self.theta_hat, du, dv)
        theta_hat = self.exp_int * (self.theta_hat + dt1_hat)

        # --- Corrector (at t_n+dt) ---
        dt2_hat = self.compute_advection(theta_hat, du, dv)
        self.theta_hat = self.exp_int * self.theta_hat + self.exp_int_mid * (dt1_hat + dt2_hat)/2
        
        # --- Add Ito forcing ---
        self.theta_hat += self.sample_random_forc()
   
    def step_SSPRK3(self):
        """Strong Stability Preserving RK3 method for Stratonovich integral (Cotter at al. 2019)."""
        du, dv = self.sample_random_flow()

        dtheta_hat = self.compute_advection_diffusion(self.theta_hat, du, dv)
        theta_hat = self.theta_hat + dtheta_hat

        dtheta_hat = self.compute_advection_diffusion(theta_hat, du, dv)
        theta_hat = ( 3*self.theta_hat + theta_hat + dtheta_hat )/4

        dtheta_hat = self.compute_advection_diffusion(theta_hat, du, dv)
        self.theta_hat = (self.theta_hat + 2*theta_hat + 2*dtheta_hat)/3 
        
        self.theta_hat += self.sample_random_forc()

    def step_RK4(self):
        """Time stepping using RK4 method with frozen random flow at stages."""
        # --- Sample noise then frozen during substeps ---
        du, dv = self.sample_random_flow()

        # --- Stage 1 at t_n ---
        dt1_hat = self.compute_advection_diffusion(self.theta_hat, du, dv)

        # --- Stage 2 at t_n+dt/2 ---
        dt2_hat = self.compute_advection_diffusion(self.theta_hat + dt1_hat/2, du, dv)

        # --- Stage 3 at t_n+dt/2 ---
        dt3_hat = self.compute_advection_diffusion(self.theta_hat + dt2_hat/2, du, dv)

        # --- Stage 4 at t_n+dt ---
        dt4_hat = self.compute_advection_diffusion(self.theta_hat + dt3_hat, du, dv)

        # --- Final updates ---
        self.theta_hat += (dt1_hat + 2*dt2_hat + 2*dt3_hat + dt4_hat)/6
        self.theta_hat += self.sample_random_forc() # add Ito forcing 
    
    def step_exp_RK4(self):
        """Time stepping using exponential RK4 method with Strang splitting.""" 
        # --- Sample noise then frozen during substeps ---
        du, dv = self.sample_random_flow()

        # --- Predictor ---
        theta_hat = self.exp_int_mid * self.theta_hat

        # --- Stage 1 at t_n ---
        dt1_hat = self.compute_advection(theta_hat, du, dv)

        # --- Stage 2 at t_n+dt/2 ---
        dt2_hat = self.compute_advection(theta_hat + dt1_hat/2, du, dv)

        # --- Stage 3 at t_n+dt/2 ---
        dt3_hat = self.compute_advection(theta_hat + dt2_hat/2, du, dv)

        # --- Stage 4 at t_n+dt ---
        dt4_hat = self.compute_advection(theta_hat + dt3_hat, du, dv)
        theta_hat += (dt1_hat + 2*dt2_hat + 2*dt3_hat + dt4_hat)/6

        # --- Corrector ---
        self.theta_hat = self.exp_int_mid * theta_hat 
        self.theta_hat += self.sample_random_forc() # add the stochastic convolution integral for the forcing
    
    def step(self):
        self.step_func()

    def setup_isotropic_spectrum(self):
        """Precompute radial wavenumbers & integration masks for isotropic spectra."""

        dkx, dky = 2*pi/self.Lx, 2*pi/self.Ly
        self.dkr = (dkx**2 + dky**2)**(1/2) # radical spacing
        kr = torch.arange(0, self.kmax, self.dkr, **self.farr_kwargs) # left border of bins

        kr_bin = torch.cat((kr[:]+self.dkr, kr[-1:]+2*self.dkr)) # create binning for spectrums
        self.ind_kr = torch.bucketize(self.k, kr_bin, right=True).flatten()
        self.filt_bin = (self.ind_kr < kr.shape[0]) & (self.ind_kr >= 0) # keep only numerical freq.
        self.kr = kr + self.dkr/2 # convert left border of the bin to center
        self.ispec_shape = (self.n_ens, len(self.kr))

    def compute_isotropic_spectrum(self, uhat, vhat=None):
        """
        Compute isotropic spectrum of a scalar/vector field.
        Input (uhat, vhat) must be rft2 coefficients with forward norm.
        Requires to already have bins and corresponding indices inside the bins of k.
        filt_bin corresponds to a mask to exclude values outside of bins.
        """

        # --- 2D spectrum ---
        spec2d = abs(uhat)**2 # scalar case
        if vhat is not None:
            spec2d += abs(vhat)**2 # vector case
        spec2d *= self.mask_int # account rft2

        # --- Integration over rings ---
        ispec = torch.zeros(self.ispec_shape, **self.farr_kwargs)
        ispec.index_add_(-1, self.ind_kr[...,self.filt_bin], spec2d.flatten(-2,-1)[...,self.filt_bin])

        return ispec / self.dkr # spectral density


#############################################################################################################


class ScalarOU2D:
    """
    Passive scalar advection in 2D time-regularized Kraichnan random flows
    (Ornstein-Uhlenbeck in time & rough in space).
    """

    def __init__(self, param):

        self._parse_param(param)
        self._setup_grid()
        self._setup_kernels()
        self._setup_solver()
        self._init_states()

    # -----------
    # Model setup
    # -----------
    def _parse_param(self, param):
        """Extract input & derived parameters."""
        # --- Bases ---
        self.nx, self.ny = param['nx'], param['ny']
        self.n_ens = param['n_ens']
        self.phys_shape = (self.n_ens, self.ny, self.nx) # physical space dim.
        self.spec_shape = (self.n_ens, self.ny, self.nx//2+1) # spectral space dim. (using rft2)
        self.Lx, self.Ly = param['Lx'], param['Ly']
        self.dx, self.dy = self.Lx/self.nx, self.Ly/self.ny
        self.dt = param['dt']
        self.sqrt_dt = self.dt**(1/2)

        # --- Physics ---
        self.alpha = param.get('alpha', 0.5)
        if not (0 <= self.alpha <= 1):
            raise ValueError("The spatial Holder exponent alpha must be in [0,1].")
        
        self.beta = param.get('beta', 0.1)
        if not (self.beta >= 0):
            raise ValueError("The temporal memory exponent beta must be positive.")        
        
        self.rho = param.get('rho', 0) 
        if not (0 <= self.rho <= 1):
            raise ValueError("The compressibility parameter rho must be in [0,1].")
        
        self.xi = 2*(self.alpha + self.beta) # effective regularity 
        self.D0 = param.get('D0', 1) # global variance constant [m^2/s]
        self.D3 = 1/(self.dt * param.get('C_dt', 100)) # temporal normalization constant [m^(2*beta)/s]
        
        self.Lf = param.get('Lf', max(self.Lx,self.Ly)/2) # forcing scale
        self.kf = 2*pi / self.Lf 
        self.epsilon = param.get('epsilon',1) # energy dissipation rate [m^2/s^3]
        
        self.kmax = pi / max(self.dx, self.dy) 
        self.k_eta = 2/param.get('C_eta',2) * self.kmax  # regularized maximal wavenumber
        self.C_kappa = param.get('C_kappa', 1)
        
        # --- Numerics ---
        self.dealias_type = param.get('dealias_type', '2/3')
        self.scheme = param.get('scheme', 'RK4')
        self.QL_mode = param.get('QL_mode', False) # Quasi-Lagrangian model to avoid sweeping effect
        self.stat_ou_init= param.get('stat_ou_init', True) # starting from stationary OU states
        
        self.device = param.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
        self.farr_kwargs = {'dtype': torch.float64, 'device': self.device}
        self.carr_kwargs = {'dtype': torch.complex128, 'device': self.device}
        
        self.rfft_kwargs = {'norm': 'forward'} # normalized by 1/(ny*nx) due to intialized in spectral space
        self.irfft_kwargs = {'s': (self.ny, self.nx), 'norm': 'forward'} # keep physical shape & no normalization
    
    def _setup_grid(self):
        """Define spectral grid, wavenumbers & masks."""
        # --- 2D wavenumbers ---
        ky = 2*pi * torch.fft.fftfreq(self.ny, d=self.dy, **self.farr_kwargs)
        kx = 2*pi * torch.fft.rfftfreq(self.nx, d=self.dx, **self.farr_kwargs)
        self.kx, self.ky = torch.meshgrid(kx, ky, indexing='xy') # shape: (ny,nx//2+1)
        self.k = (self.kx**2 + self.ky**2).sqrt()

        # --- Dealiasing mask ---
        if self.dealias_type == '2/3':
            self.mask_dealias = (self.k < (2/3)*self.kmax)
        if self.dealias_type == 'exp':
            self.mask_dealias = torch.exp(-36*(self.k/self.kmax)**36)

        # --- Integration mask (in spectral space) ---
        self.mask_int = torch.ones_like(self.k)
        self.mask_int[...,1:-1] *= 2. # double-count interior kx due to rfft2

    def _setup_kernels(self):
        """Define spectral correlation kernels from Eq. (3.1) in Chaves et al. 2003 J. Stat. Phys."""

        # --- Random flow correlation ---
        kinv = torch.zeros_like(self.k)
        mask = self.k != 0.
        kinv[mask] = self.k[mask]**(-1)
        kx_over_k = self.kx * kinv
        ky_over_k = self.ky * kinv
        
        # 2D projector
        self.sigma_xx = self.rho**(1/2) * kx_over_k**2 + (1-self.rho)**(1/2) * (1-kx_over_k**2)
        self.sigma_yy = self.rho**(1/2) * ky_over_k**2 + (1-self.rho)**(1/2) * (1-ky_over_k**2)
        self.sigma_xy = (self.rho**(1/2) - (1-self.rho)**(1/2)) * kx_over_k * ky_over_k

        # Imposed power spectrum
        spec = (self.k**2 + 1)**(-1-self.alpha) 
        spec *= torch.exp(-(self.k/self.k_eta)**2) # regularized at small-scales 
        spec[self.k==0] = 0 # ensure zero mean
        if self.dealias_type == '2/3':
            spec *= self.mask_dealias
        self.sigma_xx *= spec.sqrt()
        self.sigma_yy *= spec.sqrt()
        self.sigma_xy *= spec.sqrt()
        
        # Normalization 
        self.D1 = self.D0 / (abs(spec) * self.mask_int).sum() # m^(2-xi)/s
        self.D2 = 0.5 * self.D1 * self.D3 # m^(2-2*alpha)/s^2
        self.sigma_xx *= self.D2.sqrt()
        self.sigma_yy *= self.D2.sqrt()
        self.sigma_xy *= self.D2.sqrt()
        
        # Check norm
        sigma_norm2 = (
                (self.sigma_xx**2 + self.sigma_yy**2 + 2*self.sigma_xy**2) * self.mask_int
                ).sum()
        print(f'Squared norm of sigma = {sigma_norm2.cpu().numpy():.1f}')
        #print(f'D1 = {self.D1.cpu().numpy():.2f}')
        #print(f'D2 = {self.D2.cpu().numpy():.1f}')
        #print(f'D3 = {self.D3:.1f}')

        # Diffusion coefficient
        self.kappa = self.C_kappa * self.D1 / self.k_eta**self.xi
        
        # --- Random forcing correlation ---
        self.sigma_f = torch.exp(-0.5*(self.k/self.kf)**2) # Gaussian kernel
        self.sigma_f[0,0] = 0. # zero mean
        if self.dealias_type == '2/3':
            self.sigma_f *= self.mask_dealias
        self.sigma_f *= (self.epsilon / (abs(self.sigma_f)**2 * self.mask_int).sum()).sqrt() # normalization

    def _setup_solver(self):
        """Define stepping coefficients & operators for different schemes."""

        # --- Spectral diffusion operator ---
        if self.scheme in ('Heun', 'RK4'):
            self.D_hat = -self.kappa * self.k**2

        # --- Exponential integrator ---
        if self.scheme == 'exp_RK4':
            D_hat = -self.kappa * self.k**2
            self.exp_int_mid = torch.exp(D_hat * self.dt/2)
            mask = ((torch.exp(2*D_hat*self.dt) - 1) / (2*D_hat)).sqrt() / self.sqrt_dt
            mask[0,0] = 1. # limit when k=0
            self.sigma_f *= mask # SD of forcing -> SD of stochastic convolution

        # --- OU evolving coefficients (u_n+1|u_n) ---
        mu = self.D3 * (self.k**2 + 1)**self.beta
        self.ou_mean_coef = torch.exp(-mu * self.dt)
        self.ou_std_coef = (1 - torch.exp(-2*mu*self.dt)).sqrt()
        
        # --- OU bridge coefficients  (u_n+1/2|u_n,u_n+1) ---
        if self.scheme in ('RK4', 'exp_RK4'):
            self.mid_mean_coef = 0.5 / torch.cosh(mu*self.dt/2)
            self.mid_std_coef = torch.tanh(mu*self.dt/2).sqrt()

        # --- Select stepping funciton ---
        if self.scheme == 'Heun':
            self.step_func = self._step_Heun
        elif self.scheme == 'RK4':
            self.step_func = self._step_RK4
        elif self.scheme == 'exp_RK4':
            self.step_func = self._step_exp_RK4
        else:
            raise ValueError("Unknown time stepping method")

    def _init_states(self):
        """Initialize states varaibles."""
        # Passive scalar
        self.theta_hat = torch.zeros(self.spec_shape, **self.carr_kwargs)
        
        # Random velocity
        if self.stat_ou_init:
            self.u_hat, self.v_hat = self._sample_velocity_noise() # stationary OU states
        else:
            self.u_hat = torch.zeros_like(self.theta_hat) 
            self.v_hat = torch.zeros_like(self.theta_hat) 
    
    # -----------------------------
    # Velocity & forcing generators
    # -----------------------------
    def _sample_velocity_noise(self):
        """Generate the white-in-time & rough-in-space velocity noise in spectral space."""
        rn = torch.randn(self.phys_shape, **self.farr_kwargs) # white noise
        x_hat = torch.fft.rfft2(rn, norm='ortho') 
        y_hat = torch.fft.rfft2(torch.randn_like(rn), norm='ortho')

        un_hat = self.sigma_xx * x_hat + self.sigma_xy * y_hat # correlated in space         
        vn_hat = self.sigma_xy * x_hat + self.sigma_yy * y_hat         
        
        return un_hat, vn_hat
        
    def _ou_step(self, u_hat, v_hat):
        """Exact OU transition from u_n to u_n+1 in spectral space."""
        un_hat, vn_hat = self._sample_velocity_noise()
        
        u_hat_next = self.ou_mean_coef * u_hat + self.ou_std_coef * un_hat
        v_hat_next = self.ou_mean_coef * v_hat + self.ou_std_coef * vn_hat
        
        return u_hat_next, v_hat_next
    
    def _ou_bridge(self, u_hat, v_hat, u_hat_next, v_hat_next):
        """Exact OU bridge u_n+1/2 | (u_n, u_n+1) in spectral space."""
        un_hat, vn_hat = self._sample_velocity_noise()
        
        u_hat_mid = self.mid_mean_coef * (u_hat + u_hat_next) + self.mid_std_coef * un_hat
        v_hat_mid = self.mid_mean_coef * (v_hat + v_hat_next) + self.mid_std_coef * vn_hat                
        
        return u_hat_mid, v_hat_mid

    def get_phys_velocity(self, u_hat, v_hat):
        u = torch.fft.irfft2(u_hat, **self.irfft_kwargs)
        v = torch.fft.irfft2(v_hat, **self.irfft_kwargs)
        
        # Optional quasi-Lagrangian mode
        if self.QL_mode:
            u, v = u - u[:,0,0], v - v[:,0,0]
        
        return u, v
    
    def _sample_random_forc(self):
        """Generate the white-in-time & colored-in-space forcing noise in spectral space."""
        dW = self.sqrt_dt * torch.randn(self.phys_shape, **self.farr_kwargs)
        
        return self.sigma_f * torch.fft.rfft2(dW, norm='ortho')
    
    # ----------------
    # Scalar operators
    # ----------------
    def _compute_advection(self, theta_hat, u, v):
        """Compute the scalar advection by the random flow using pseudo-spectral method."""
        # --- Scalar gradient (spectral -> physical) ---
        dx_theta = torch.fft.irfft2(1j*self.kx * theta_hat, **self.irfft_kwargs)
        dy_theta = torch.fft.irfft2(1j*self.ky * theta_hat, **self.irfft_kwargs)

        # --- Scalar advection (physical -> spectral) ---
        dtheta_hat = -torch.fft.rfft2(u*dx_theta + v*dy_theta, **self.rfft_kwargs)
        
        return dtheta_hat * self.mask_dealias # dealiasing

    def _compute_advection_diffusion(self, theta_hat, u, v):
        """Compute advection & diffusion of passive scalar."""

        return self._compute_advection(theta_hat, u, v) + self.D_hat * theta_hat

    # -------------
    # Time stepping
    # -------------
    def _step_Heun(self):
        """Time stepping using the Heun's RK2 method."""

        # --- Predictor using u_n ---
        u, v = self.get_phys_velocity(self.u_hat, self.v_hat)
        k1_hat = self._compute_advection_diffusion(self.theta_hat, u, v)

        # --- Corrector using u_n+1 ---
        self.u_hat, self.v_hat = self._ou_step(self.u_hat, self.v_hat)
        u, v = self.get_phys_velocity(self.u_hat, self.v_hat)
        k2_hat = self._compute_advection_diffusion(self.theta_hat + self.dt*k1_hat, u, v)
        
        # --- Update with forcing (Ito) ---
        self.theta_hat += self.dt * (k1_hat + k2_hat)/2 
        self.theta_hat += self._sample_random_forc()

    def _step_RK4(self):
        """Time stepping using the RK4 method."""
       
        # --- OU states ---
        u_now, v_now = self.get_phys_velocity(self.u_hat, self.v_hat)        
        
        u_hat_next, v_hat_next = self._ou_step(self.u_hat, self.v_hat)
        u_next, v_next = self.get_phys_velocity(u_hat_next, v_hat_next)        

        u_hat_mid, v_hat_mid = self._ou_bridge(self.u_hat, self.v_hat, u_hat_next, v_hat_next)
        u_mid, v_mid = self.get_phys_velocity(u_hat_mid, v_hat_mid)        
        
        self.u_hat, self.v_hat = u_hat_next, v_hat_next

        # --- RK stages ---
        k1_hat = self._compute_advection_diffusion(self.theta_hat, u_now, v_now)
        k2_hat = self._compute_advection_diffusion(self.theta_hat + self.dt*k1_hat/2, u_mid, v_mid)
        k3_hat = self._compute_advection_diffusion(self.theta_hat + self.dt*k2_hat/2, u_mid, v_mid)
        k4_hat = self._compute_advection_diffusion(self.theta_hat + self.dt*k3_hat, u_next, v_next)

        self.theta_hat += self.dt * (k1_hat + 2*k2_hat + 2*k3_hat + k4_hat)/6 
        self.theta_hat += self._sample_random_forc()

    def _step_exp_RK4(self):
        """Time stepping using the exponential RK4 method with Strang splitting."""
       
        # --- OU states ---
        u_now, v_now = self.get_phys_velocity(self.u_hat, self.v_hat)        
        
        u_hat_next, v_hat_next = self._ou_step(self.u_hat, self.v_hat)
        u_next, v_next = self.get_phys_velocity(u_hat_next, v_hat_next)        

        u_hat_mid, v_hat_mid = self._ou_bridge(self.u_hat, self.v_hat, u_hat_next, v_hat_next)
        u_mid, v_mid = self.get_phys_velocity(u_hat_mid, v_hat_mid)        
        
        self.u_hat, self.v_hat = u_hat_next, v_hat_next

        # --- Predictor ---
        theta_hat = self.exp_int_mid * self.theta_hat

        # --- RK stages ---
        k1_hat = self._compute_advection(theta_hat, u_now, v_now)
        k2_hat = self._compute_advection(theta_hat + self.dt*k1_hat/2, u_mid, v_mid)
        k3_hat = self._compute_advection(theta_hat + self.dt*k2_hat/2, u_mid, v_mid)
        k4_hat = self._compute_advection(theta_hat + self.dt*k3_hat, u_next, v_next)
        theta_hat += self.dt * (k1_hat + 2*k2_hat + 2*k3_hat + k4_hat)/6 

        # --- Corrector ---
        self.theta_hat = self.exp_int_mid * theta_hat + self._sample_random_forc()
    
    def step(self):
        self.step_func()

    def setup_isotropic_spectrum(self):
        """Precompute radial wavenumbers & integration masks for isotropic spectra."""

        dkx, dky = 2*pi/self.Lx, 2*pi/self.Ly
        self.dkr = (dkx**2 + dky**2)**(1/2) # radical spacing
        kr = torch.arange(0, self.kmax, self.dkr, **self.farr_kwargs) # left border of bins

        kr_bin = torch.cat((kr[:]+self.dkr, kr[-1:]+2*self.dkr)) # create binning for spectrums
        self.ind_kr = torch.bucketize(self.k, kr_bin, right=True).flatten()
        self.filt_bin = (self.ind_kr < kr.shape[0]) & (self.ind_kr >= 0) # keep only numerical freq.
        self.kr = kr + self.dkr/2 # convert left border of the bin to center
        self.ispec_shape = (self.n_ens, len(self.kr))

    def compute_isotropic_spectrum(self, uhat, vhat=None):
        """
        Compute isotropic spectrum of a scalar/vector field.
        Input (uhat, vhat) must be rft2 coefficients with forward norm.
        Requires to already have bins and corresponding indices inside the bins of k.
        filt_bin corresponds to a mask to exclude values outside of bins.
        """

        # --- 2D spectrum ---
        spec2d = abs(uhat)**2 # scalar case
        if vhat is not None:
            spec2d += abs(vhat)**2 # vector case
        spec2d *= self.mask_int # account rft2

        # --- Integration over rings ---
        ispec = torch.zeros(self.ispec_shape, **self.farr_kwargs)
        ispec.index_add_(-1, self.ind_kr[...,self.filt_bin], spec2d.flatten(-2,-1)[...,self.filt_bin])

        return ispec / self.dkr # spectral density



