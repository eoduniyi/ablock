import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import scipy.ndimage as ndi

class MolecularMultiWellPotential:
    """
    Canonical 3-Basin Conformational Free-Energy Surface.
    Basin A: (-1.0, 1.0), depth = 3.5 kcal/mol, width = 0.55
    Basin B: (1.0, -0.5), depth = 4.0 kcal/mol, width = 0.60
    Basin C: (-0.5, -1.0), depth = 3.2 kcal/mol, width = 0.50
    Harmonic confinement: 0.20 * ||x||^2
    """
    def __init__(self, device='cpu'):
        self.device = device
        self.centers = torch.tensor([
            [-1.0, 1.0],
            [1.0, -0.5],
            [-0.5, -1.0]
        ], dtype=torch.float32, device=device)
        self.depths = torch.tensor([3.5, 4.0, 3.2], dtype=torch.float32, device=device)
        self.widths = torch.tensor([0.55, 0.60, 0.50], dtype=torch.float32, device=device)
        
    def __call__(self, x):
        dev = x.device
        centers = self.centers.to(dev)
        depths = self.depths.to(dev)
        widths = self.widths.to(dev)
        v_total = torch.zeros(x.shape[0], dtype=torch.float32, device=dev)
        for i in range(3):
            dist_sq = torch.sum((x - centers[i])**2, dim=1)
            v_total -= depths[i] * torch.exp(-dist_sq / (2 * widths[i]))
        v_confinement = 0.20 * torch.sum(x**2, dim=1)
        return v_total + v_confinement

    def compute_gradient(self, x):
        x_req = x.detach().clone().requires_grad_(True)
        v = self(x_req)
        grad = torch.autograd.grad(v.sum(), x_req)[0]
        return grad

    def true_score(self, x):
        return -self.compute_gradient(x)


def build_glyph_potential(resolution=400, char='G'):
    """
    Non-Convex Typography Glyph Potential ('G') with circular boundary confinement.
    Returns:
      V: (H, W) float array of potential values
      mask: (H, W) binary float array of glyph stroke interior
      dish_info: (cx, cy, r_dish) aperture geometry
    """
    img = Image.new('L', (resolution, resolution), color=0)
    draw = ImageDraw.Draw(img)
    font = None
    for p in [
        '/System/Library/Fonts/Helvetica.ttc',
        '/System/Library/Fonts/Supplemental/Arial Bold.ttf',
        '/System/Library/Fonts/Supplemental/Arial.ttf',
        '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
    ]:
        try:
            font = ImageFont.truetype(p, int(resolution * 0.70))
            break
        except Exception:
            pass
    if font is None:
        font = ImageFont.load_default()

    bbox = draw.textbbox((0, 0), char, font=font)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(((resolution - w) / 2 - bbox[0], (resolution - h) / 2 - bbox[1]), char, fill=255, font=font)
    mask = (np.array(img) > 128).astype(float)
    H, W = mask.shape

    density = ndi.gaussian_filter(mask, sigma=7.5)
    density = density / density.max()
    V = -np.log(density + 1e-3)

    y_coords, x_coords = np.ogrid[:H, :W]
    cx, cy = W / 2.0, H / 2.0
    r_dish = min(H, W) * 0.44
    dish_dist = np.sqrt((x_coords - cx)**2 + (y_coords - cy)**2)
    dish_wall = np.maximum(0, dish_dist - r_dish)
    V += (dish_wall**2) * 0.08

    return V, mask, (cx, cy, r_dish)


class GlyphPotential:
    """Wrapper class around build_glyph_potential for unit tests and modular use."""
    def __init__(self, resolution=400, char='G'):
        self.resolution = resolution
        self.V, self.glyph_mask, self.dish_info = build_glyph_potential(resolution=resolution, char=char)
        self.gy, self.gx = np.gradient(self.V)


class MullerBrownPotential:
    """
    Classic 2D Müller-Brown potential energy surface (Müller & Brown, 1979) with
    three local minima and two saddle points:
      - Minimum A (global): (-0.558,  1.442)
      - Minimum B (middle): (-0.050,  0.467)
      - Minimum C (right):  ( 0.623,  0.028)
    Scaled by `scale` (default 0.05) so barriers are ~5.3 units at kBT = 1.0.
    """
    def __init__(self, scale=0.05, device='cpu'):
        self.scale = scale
        self.device = device
        self.A = torch.tensor([-200.0, -100.0, -170.0, 15.0], dtype=torch.float32, device=device)
        self.a = torch.tensor([-1.0, -1.0, -6.5, 0.7], dtype=torch.float32, device=device)
        self.b = torch.tensor([0.0, 0.0, 11.0, 0.6], dtype=torch.float32, device=device)
        self.c = torch.tensor([-10.0, -10.0, -6.5, 0.7], dtype=torch.float32, device=device)
        self.x0 = torch.tensor([1.0, 0.0, -0.5, -1.0], dtype=torch.float32, device=device)
        self.y0 = torch.tensor([0.0, 0.5, 1.5, 1.0], dtype=torch.float32, device=device)
        self.minima = torch.tensor([
            [-0.558, 1.442],
            [-0.050, 0.467],
            [0.623, 0.028],
        ], dtype=torch.float32, device=device)
        self.domain = ((-1.5, 1.2), (-0.2, 2.0))

    def __call__(self, x):
        dev = x.device
        A, a, b, c = self.A.to(dev), self.a.to(dev), self.b.to(dev), self.c.to(dev)
        x0, y0 = self.x0.to(dev), self.y0.to(dev)
        dx = x[:, 0:1] - x0.unsqueeze(0)
        dy = x[:, 1:2] - y0.unsqueeze(0)
        expo = torch.clamp(a * dx**2 + b * dx * dy + c * dy**2, min=-50.0, max=20.0)
        v = torch.sum(A * torch.exp(expo), dim=1)
        return self.scale * v

    def compute_gradient(self, x):
        x_req = x.detach().clone().requires_grad_(True)
        v = self(x_req)
        return torch.autograd.grad(v.sum(), x_req)[0]

    def true_score(self, x):
        return -self.compute_gradient(x)


class AlanineDipeptideTorusPotential:
    """
    2D periodic Ramachandran free-energy surface on the dihedral torus
    (phi, psi) in [-pi, pi]^2 modeling the four canonical Alanine Dipeptide basins:
      - C7_eq / beta: (-1.40,  2.60) rad  (deepest basin)
      - alpha_R:      (-1.20, -0.70) rad  (right-handed helix)
      - C7_ax:        ( 1.10, -1.20) rad  (axial conformation, high barrier)
      - alpha_L:      ( 1.00,  0.90) rad  (left-handed helix, high barrier)
    Uses periodic von Mises kernels so V(phi, psi) is C^inf and strictly 2*pi-periodic.
    """
    def __init__(self, device='cpu'):
        self.device = device
        self.centers = torch.tensor([
            [-1.40,  2.60],   # C7_eq / beta
            [-1.20, -0.70],   # alpha_R
            [ 1.10, -1.20],   # C7_ax
            [ 1.00,  0.90],   # alpha_L
        ], dtype=torch.float32, device=device)
        self.depths = torch.tensor([4.5, 4.1, 2.8, 3.0], dtype=torch.float32, device=device)
        self.k_phi = torch.tensor([2.6, 2.8, 3.2, 3.0], dtype=torch.float32, device=device)
        self.k_psi = torch.tensor([2.2, 2.6, 3.0, 2.8], dtype=torch.float32, device=device)
        self.domain = ((-np.pi, np.pi), (-np.pi, np.pi))

    def __call__(self, x):
        dev = x.device
        centers = self.centers.to(dev)
        depths = self.depths.to(dev)
        k_phi = self.k_phi.to(dev)
        k_psi = self.k_psi.to(dev)

        phi = x[:, 0:1]
        psi = x[:, 1:2]
        dphi = phi - centers[:, 0].unsqueeze(0)
        dpsi = psi - centers[:, 1].unsqueeze(0)
        # Periodic von Mises-style wells normalized to peak 1 at each center
        wells = torch.exp(k_phi * (torch.cos(dphi) - 1.0) + k_psi * (torch.cos(dpsi) - 1.0))
        # Add mild steric backbone barrier along phi = 0 (syn-eclipsed clash)
        steric_wall = 1.6 * torch.exp(-4.0 * (1.0 - torch.cos(x[:, 0])))
        return -torch.sum(depths * wells, dim=1) + steric_wall

    def compute_gradient(self, x):
        x_req = x.detach().clone().requires_grad_(True)
        v = self(x_req)
        return torch.autograd.grad(v.sum(), x_req)[0]

    def true_score(self, x):
        return -self.compute_gradient(x)
