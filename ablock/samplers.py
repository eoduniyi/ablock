import time
import numpy as np
import torch
from .metrics import calc_basin_masks
from .models import apply_clifford_rotor_dilator, apply_direct_sum_clifford_rotor_dilator

def simulate_multiwell_ensemble(
    method,
    model,
    x_init,
    num_steps=1000,
    dt=0.015,
    kBT=0.6,
    gamma=1.0
):
    """
    Simulates a particle ensemble on the 3-basin conformational landscape.
    Supported methods:
      - 'brownian': f = 0
      - 'langevin': f = -grad V_theta
      - 'dilator_only': f = -kappa * grad V_theta (matched contraction, sigma = 0)
      - 'rotor_only': f = sigma * I * grad V_theta (kappa = 0)
      - 'ablock': f = (sigma * I - kappa) * grad V_theta
    Returns:
      x_final, trajectory, elapsed_sec, stats_dict
    """
    x = x_init.clone()
    dev = x.device
    num_agents = x.shape[0]
    noise_amp = float(np.sqrt(2.0 * kBT * dt / gamma))
    
    trajectory = []
    visited_BC = torch.zeros(num_agents, dtype=torch.bool, device=dev)
    last_basin = torch.zeros(num_agents, dtype=torch.long, device=dev)
    transitions = 0
    
    t0 = time.time()
    for step in range(num_steps):
        if step % 2 == 0:
            trajectory.append(x[0].detach().cpu().numpy().copy())
            
        if method == 'brownian':
            x = x + noise_amp * torch.randn_like(x)
        elif method == 'langevin':
            x_req = x.detach().requires_grad_(True)
            V, _, _ = model(x_req)
            gradV = torch.autograd.grad(V.sum(), x_req)[0]
            x = x - (dt / gamma) * gradV + noise_amp * torch.randn_like(x)
        elif method == 'dilator_only':
            x_req = x.detach().requires_grad_(True)
            V, _, kappa = model(x_req)
            gradV = torch.autograd.grad(V.sum(), x_req)[0]
            x = (x - dt * kappa.detach() * gradV + noise_amp * torch.randn_like(x)).detach()
        elif method == 'rotor_only':
            x_req = x.detach().requires_grad_(True)
            V, sigma, _ = model(x_req)
            gradV = torch.autograd.grad(V.sum(), x_req)[0]
            flow = apply_clifford_rotor_dilator(gradV, sigma=sigma.detach(), kappa=0.0)
            x = (x + dt * flow + noise_amp * torch.randn_like(x)).detach()
        elif method == 'ablock':
            x_req = x.detach().requires_grad_(True)
            V, sigma, kappa = model(x_req)
            gradV = torch.autograd.grad(V.sum(), x_req)[0]
            flow = apply_clifford_rotor_dilator(gradV, sigma=sigma.detach(), kappa=kappa.detach())
            x = (x + dt * flow + noise_amp * torch.randn_like(x)).detach()
        else:
            raise ValueError(f"Unknown method: {method}")
            
        inA, inB, inC = calc_basin_masks(x)
        visited_BC |= (inB | inC)
        new_basin = last_basin.clone()
        new_basin[inA] = 0
        new_basin[inB] = 1
        new_basin[inC] = 2
        transitions += int((new_basin != last_basin).sum().item())
        last_basin = new_basin
        
    elapsed = time.time() - t0
    stats = {
        'visited_bc_pct': float(visited_BC.float().mean().item() * 100.0),
        'transitions_per_particle': float(transitions / num_agents)
    }
    return x, trajectory, elapsed, stats


def _wrap_torus(x):
    """Wrap periodic dihedral angles into [-pi, pi]."""
    return (x + np.pi) % (2.0 * np.pi) - np.pi


def simulate_measure_preserving_sde(
    potential_or_model,
    x_init,
    sigma=None,
    kappa=None,
    num_steps=2000,
    dt=0.005,
    kBT=1.0,
    gamma=1.0,
    integrator='heun',
    periodic=False,
    is_neural_model=False,
    record_every=200,
    max_grad_norm=None,
):
    """
    Simulates overdamped non-reversible Clifford Langevin dynamics:
      dx = gamma^{-1} (sigma(V) I - kappa) grad V(x) dt + sqrt(2 kBT / gamma) dW_t

    Coefficient resolution:
      - When `is_neural_model=True`, `sigma=None` and `kappa=None` use the model's
        own `(sigma, kappa)` outputs by default; passing explicit values overrides them.
      - When `is_neural_model=False`, `sigma=None` defaults to `1.5` and `kappa=None`
        defaults to `1.0`.

    Stationarity note:
      - `max_grad_norm` defaults to `None` (no clipping) so the continuous-time
        Fokker-Planck stationarity condition is not silently altered. Enabling
        `max_grad_norm` rescales the drift without rescaling noise and breaks exact
        Boltzmann stationarity wherever clipping activates.

    Supports:
      - `integrator='heun'` (2nd-order predictor-corrector for the drift)
      - `integrator='euler'` (standard Euler-Maruyama)
      - `periodic=True` (wraps coordinates onto [-pi, pi]^{2K} for dihedral tori)
      - Direct-sum 2K-dimensional spaces via `apply_direct_sum_clifford_rotor_dilator`

    Returns:
      x_final, snapshots_dict ({step: np.ndarray}), elapsed_sec
    """
    x = x_init.clone()
    noise_amp = float(np.sqrt(2.0 * kBT * dt / gamma))
    snapshots = {0: x.detach().cpu().numpy().copy()}

    def compute_drift(pos):
        pos_req = pos.detach().requires_grad_(True)
        if is_neural_model:
            V, sig_out, kap_out = potential_or_model(pos_req)
            gradV = torch.autograd.grad(V.sum(), pos_req)[0]
            sig_use = sig_out.detach() if sigma is None else sigma
            kap_use = kap_out.detach() if kappa is None else kappa
        else:
            V = potential_or_model(pos_req)
            gradV = torch.autograd.grad(V.sum(), pos_req)[0]
            sig_eff = 1.5 if sigma is None else sigma
            kap_eff = 1.0 if kappa is None else kappa
            sig_use = sig_eff(V.detach()) if callable(sig_eff) else sig_eff
            kap_use = kap_eff

        if max_grad_norm is not None:
            gnorm = torch.linalg.norm(gradV, dim=1, keepdim=True).clamp(min=1e-8)
            scale = torch.clamp(max_grad_norm / gnorm, max=1.0)
            gradV = gradV * scale

        flow = apply_direct_sum_clifford_rotor_dilator(gradV, sigma=sig_use, kappa=kap_use) / gamma
        return flow.detach()

    t0 = time.time()
    for step in range(1, num_steps + 1):
        dW = noise_amp * torch.randn_like(x)
        f1 = compute_drift(x)
        if integrator == 'heun':
            x_pred = x + dt * f1 + dW
            if periodic:
                x_pred = _wrap_torus(x_pred)
            f2 = compute_drift(x_pred)
            x = x + 0.5 * dt * (f1 + f2) + dW
        elif integrator == 'euler':
            x = x + dt * f1 + dW
        else:
            raise ValueError(f"Unknown integrator: {integrator}")

        if periodic:
            x = _wrap_torus(x)

        if record_every and (step % record_every == 0 or step == num_steps):
            snapshots[step] = x.detach().cpu().numpy().copy()

    elapsed = time.time() - t0
    return x, snapshots, elapsed
