import torch
import torch.nn as nn
import torch.nn.functional as F

class CliffordScoreNet(nn.Module):
    """
    Clifford Neural Score Network in Cl(2,0).
    Maps 2D conformational coordinate x -> (V_theta(x), sigma(x), kappa(x)):
      - V_theta(x): Learned scalar potential field (score s_theta(x) = -grad_x V_theta(x))
      - sigma(x): Bivector rotor chirality coefficient in [-1.5, 1.5]
      - kappa(x): Restoring dilator contraction coefficient in [0.1, inf)
    """
    def __init__(self, hidden_dim=64):
        super(CliffordScoreNet, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3)
        )
        
    def forward(self, x):
        out = self.net(x)
        V = out[:, 0:1]
        sigma = torch.tanh(out[:, 1:2]) * 1.5
        kappa = F.softplus(out[:, 2:3]) + 0.1
        return V, sigma, kappa


def apply_clifford_rotor_dilator(grad_v, sigma=1.2, kappa=0.6, chirality=1.0):
    """
    Applies the Geometric Algebra Cl(2,0) multivector rotor-dilator operator:
      f(x) = (sigma * I - kappa) * grad V(x)
    where I = e1 ^ e2 (I^2 = -1) rotates 2D vectors by 90 degrees counterclockwise:
      I * grad V = (-dV/dy, dV/dx)^T
    """
    rotor_grad_v = torch.stack([-grad_v[:, 1], grad_v[:, 0]], dim=1)
    if isinstance(chirality, torch.Tensor) and chirality.dim() == 1:
        chirality = chirality.unsqueeze(1)
    if isinstance(sigma, torch.Tensor) and sigma.dim() == 1:
        sigma = sigma.unsqueeze(1)
    if isinstance(kappa, torch.Tensor) and kappa.dim() == 1:
        kappa = kappa.unsqueeze(1)
    return (sigma * chirality) * rotor_grad_v - kappa * grad_v


class MeasurePreservingCliffordNet(nn.Module):
    """
    Measure-Preserving Clifford Neural Score Network in Cl(2,0) (Proposition 1).
    Guarantees div(J_irr(rho_B)) == 0 identically by construction:
      - V_theta(x): Scalar potential network R^2 -> R
      - sigma(V_theta): 1D level-set rotor function R -> [-sigma_scale, +sigma_scale]
        so grad sigma(V_theta) = sigma'(V_theta) grad V_theta is strictly orthogonal
        to I * grad V_theta everywhere.
      - kappa: Constant calibrated dilator (e.g. kBT for dimensionless DSM potentials,
        or 1.0 for exact physical potentials) preserving rho_B(x) ~ exp(-kappa V_theta / kBT).
    """
    def __init__(self, hidden_dim=64, kappa=1.0, sigma_scale=1.5, constant_sigma=None):
        super().__init__()
        self.V_net = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.sigma_scale = float(sigma_scale)
        self.constant_sigma = constant_sigma
        self.register_buffer("kappa_val", torch.tensor(float(kappa), dtype=torch.float32))
        self.sigma_net = nn.Sequential(
            nn.Linear(1, 16),
            nn.Tanh(),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        V = self.V_net(x)
        if self.constant_sigma is not None:
            sigma = torch.full_like(V, float(self.constant_sigma))
        else:
            sigma = torch.tanh(self.sigma_net(V)) * self.sigma_scale
        kappa = self.kappa_val.expand_as(V)
        return V, sigma, kappa


def apply_direct_sum_clifford_rotor_dilator(grad_v, sigma, kappa):
    """
    Applies the direct-sum planar Clifford operator \\bigoplus_{k=1}^K Cl(2,0)
    to a 2K-dimensional gradient tensor grad_v of shape (N, 2K).
    Scales linearly as O(K * N) rather than O(2^{2K} * N).
      - grad_v: (N, 2K)
      - sigma:  scalar or (N, 1) or (N, K)
      - kappa:  scalar or (N, 1) or (N, K)
    """
    N, D = grad_v.shape
    if D % 2 != 0:
        raise ValueError(f"Direct-sum Cl(2,0) requires even dimension 2K, got {D}.")
    K = D // 2
    pairs = grad_v.view(N, K, 2)
    rotor_pairs = torch.stack([-pairs[:, :, 1], pairs[:, :, 0]], dim=-1)

    if isinstance(sigma, torch.Tensor):
        sigma_t = sigma.view(N, -1, 1)
    else:
        sigma_t = float(sigma)
    if isinstance(kappa, torch.Tensor):
        kappa_t = kappa.view(N, -1, 1)
    else:
        kappa_t = float(kappa)

    flow_pairs = sigma_t * rotor_pairs - kappa_t * pairs
    return flow_pairs.reshape(N, D)


class DirectSumCliffordNet(nn.Module):
    """
    Direct-sum \\bigoplus_{k=1}^K Cl(2,0) neural score network for 2K-dimensional
    coupled dihedral spaces (e.g., K Ramachandran (phi_k, psi_k) hinges).
    Outputs scalar potential V_theta(x), K level-set rotor channels sigma_k(V_theta),
    and constant calibrated dilator kappa.
    """
    def __init__(self, num_pairs=2, hidden_dim=64, kappa=1.0, sigma_scale=1.5):
        super().__init__()
        self.num_pairs = num_pairs
        self.dim = 2 * num_pairs
        self.sigma_scale = float(sigma_scale)
        self.register_buffer("kappa_val", torch.tensor(float(kappa), dtype=torch.float32))
        self.V_net = nn.Sequential(
            nn.Linear(self.dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.sigma_net = nn.Sequential(
            nn.Linear(1, 16),
            nn.Tanh(),
            nn.Linear(16, num_pairs),
        )

    def forward(self, x):
        V = self.V_net(x)
        sigma = torch.tanh(self.sigma_net(V)) * self.sigma_scale  # (N, K)
        kappa = self.kappa_val.expand(x.shape[0], self.num_pairs)
        return V, sigma, kappa
