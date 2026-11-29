import numpy as np
import torch
from src.potentials import MullerBrownPotential, AlanineDipeptideTorusPotential
from src.models import (
    MeasurePreservingCliffordNet,
    DirectSumCliffordNet,
    apply_direct_sum_clifford_rotor_dilator,
)
from src.samplers import simulate_measure_preserving_sde


def test_measure_preserving_zero_circulatory_divergence():
    """Verify Proposition 1: div(sigma(V_theta) * I * grad V_theta * rho_B) == 0 identically."""
    torch.manual_seed(0)
    kBT = 0.6
    model = MeasurePreservingCliffordNet(hidden_dim=32, kappa=kBT, sigma_scale=1.5)
    pts = (torch.rand(64, 2) - 0.5) * 3.0
    pts.requires_grad_(True)

    V, sigma, kappa = model(pts)
    grad_V = torch.autograd.grad(V.sum(), pts, create_graph=True)[0]
    I_grad_V = torch.stack([-grad_V[:, 1], grad_V[:, 0]], dim=1)

    rho_B = torch.exp(-(kappa * V) / kBT)
    J_irr = sigma * I_grad_V * rho_B

    div_x = torch.autograd.grad(J_irr[:, 0].sum(), pts, retain_graph=True)[0][:, 0]
    div_y = torch.autograd.grad(J_irr[:, 1].sum(), pts, retain_graph=False)[0][:, 1]
    max_div = torch.abs(div_x + div_y).max().item()
    assert max_div < 1e-4, f"Expected near-zero circulatory divergence, got {max_div}"


def test_direct_sum_clifford_orthogonality():
    """Verify \\bigoplus_{k=1}^K Cl(2,0) rotor orthogonality in 2K=8 dimensions."""
    torch.manual_seed(1)
    model = DirectSumCliffordNet(num_pairs=4, hidden_dim=32, kappa=1.0)
    x = torch.randn(32, 8, requires_grad=True)
    V, sigma, kappa = model(x)
    assert V.shape == (32, 1)
    assert sigma.shape == (32, 4)
    assert kappa.shape == (32, 4)

    grad_V = torch.autograd.grad(V.sum(), x)[0]
    rotor_only = apply_direct_sum_clifford_rotor_dilator(grad_V, sigma=sigma, kappa=0.0)
    dot = torch.sum(grad_V * rotor_only, dim=1)
    assert torch.allclose(dot, torch.zeros_like(dot), atol=1e-5)


def test_muller_brown_and_alanine_dipeptide_potentials():
    mb = MullerBrownPotential(scale=0.05)
    v_min = mb(mb.minima)
    assert v_min.shape == (3,)
    # Global minimum A should be lower than middle minimum B
    assert v_min[0] < v_min[1]

    ad = AlanineDipeptideTorusPotential()
    pts = torch.tensor([[-1.4, 2.6], [1.0, 0.9]], dtype=torch.float32)
    pts_shifted = pts + 2.0 * np.pi
    assert ad(pts).shape == (2,), f"Expected shape (2,), got {ad(pts).shape}"
    assert torch.allclose(ad(pts), ad(pts_shifted), atol=1e-5), "Alanine dipeptide potential must be 2pi-periodic"


def test_heun_integrator_and_torus_wrapping():
    torch.manual_seed(42)
    ad = AlanineDipeptideTorusPotential()
    x0 = torch.tensor([[-1.4, 2.6]]).repeat(64, 1) + 0.1 * torch.randn(64, 2)
    x_final, snaps, elapsed = simulate_measure_preserving_sde(
        ad,
        x0,
        sigma=2.0,
        kappa=1.0,
        num_steps=50,
        dt=0.01,
        kBT=1.0,
        integrator='heun',
        periodic=True,
        record_every=25,
    )
    assert x_final.shape == (64, 2)
    assert torch.isfinite(x_final).all()
    assert x_final.min().item() >= -np.pi - 1e-5
    assert x_final.max().item() <= np.pi + 1e-5
    assert 0 in snaps and 25 in snaps and 50 in snaps
    assert elapsed > 0
