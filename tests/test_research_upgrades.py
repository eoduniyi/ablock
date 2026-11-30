import inspect
import numpy as np
import torch
from ablock.potentials import MullerBrownPotential, AlanineDipeptideTorusPotential
from ablock.models import (
    MeasurePreservingCliffordNet,
    DirectSumCliffordNet,
    apply_direct_sum_clifford_rotor_dilator,
)
from ablock.samplers import simulate_measure_preserving_sde
from ablock.metrics import calc_sliced_w1, calc_torus_sliced_w1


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


def test_neural_model_coefficients_are_used_by_default():
    """Regression test: simulate_measure_preserving_sde must use model's (sigma, kappa) by default."""
    sig_params = inspect.signature(simulate_measure_preserving_sde).parameters
    assert sig_params["sigma"].default is None
    assert sig_params["kappa"].default is None
    assert sig_params["max_grad_norm"].default is None

    torch.manual_seed(7)
    m1 = MeasurePreservingCliffordNet(hidden_dim=16, kappa=0.5, constant_sigma=0.0)
    m2 = MeasurePreservingCliffordNet(hidden_dim=16, kappa=0.5, constant_sigma=2.5)
    m2.V_net.load_state_dict(m1.V_net.state_dict())

    x0 = torch.randn(32, 2)
    torch.manual_seed(99)
    x1, _, _ = simulate_measure_preserving_sde(m1, x0, num_steps=20, dt=0.01, is_neural_model=True)
    torch.manual_seed(99)
    x2, _, _ = simulate_measure_preserving_sde(m2, x0, num_steps=20, dt=0.01, is_neural_model=True)
    assert not torch.allclose(x1, x2, atol=1e-4), "Model sigma/kappa outputs were ignored!"
    assert not x1.requires_grad and x1.grad_fn is None, "Sampler must not retain autograd graph across steps!"
    assert not x2.requires_grad and x2.grad_fn is None, "Sampler must not retain autograd graph across steps!"


def test_torus_sliced_w1_seam_invariance():
    """Regression test: points across the +/-pi seam are adjacent under calc_torus_sliced_w1."""
    np.random.seed(0)
    pts_pos = np.full((200, 2), np.pi - 0.01)
    pts_neg = np.full((200, 2), -np.pi + 0.01)
    w1_euclid = calc_sliced_w1(pts_pos, pts_neg)
    w1_torus = calc_torus_sliced_w1(pts_pos, pts_neg)
    assert w1_euclid > 3.0
    assert w1_torus < 0.05, f"Expected near-zero torus W1 across +/-pi seam, got {w1_torus}"

    # Unequal sample counts (3 particles vs 4 reference samples) must work cleanly
    w1_unequal = calc_torus_sliced_w1(pts_pos[:3], pts_neg[:4])
    assert np.isfinite(w1_unequal) and w1_unequal < 0.05
