import numpy as np
import torch
from scipy.stats import wasserstein_distance


def calc_sliced_w1(pts_np, gt_particles, num_projections=64):
    """
    Computes Sliced 1-Wasserstein Distance (W1) across `num_projections` random 1D projections.
    Supports both equal and unequal sample counts (N != M).
    """
    dim = pts_np.shape[1]
    projections = np.random.randn(num_projections, dim)
    projections /= np.linalg.norm(projections, axis=1, keepdims=True)
    proj_gt = np.dot(gt_particles, projections.T)
    proj_sample = np.dot(pts_np, projections.T)
    if pts_np.shape[0] == gt_particles.shape[0]:
        return float(np.mean(np.abs(np.sort(proj_gt, axis=0) - np.sort(proj_sample, axis=0))))
    dists = [
        wasserstein_distance(proj_sample[:, m], proj_gt[:, m])
        for m in range(num_projections)
    ]
    return float(np.mean(dists))


def calc_torus_sliced_w1(pts_np, gt_particles, num_projections=64):
    """
    Computes a periodicity-respecting Sliced 1-Wasserstein Distance on the flat
    torus T^d = [-pi, pi]^d by embedding each angle theta -> (cos(theta), sin(theta))
    in R^{2d} before random unit projection. Points across the +/-pi seam have zero
    artificial boundary discontinuity.
    """
    emb_sample = np.concatenate([np.cos(pts_np), np.sin(pts_np)], axis=1)
    emb_gt = np.concatenate([np.cos(gt_particles), np.sin(gt_particles)], axis=1)
    return calc_sliced_w1(emb_sample, emb_gt, num_projections=num_projections)


def calc_fes_rmse(pts_np, potential_fn, kBT=0.6, bins=35):
    """
    Computes Free Energy Surface (FES) Reconstruction RMSE (kcal/mol)
    across metastable basins (V(x) < -1.2 kcal/mol).
    """
    hist, xedges, yedges = np.histogram2d(
        pts_np[:, 0], pts_np[:, 1],
        bins=bins, range=[[-2.2, 2.2], [-2.2, 2.2]]
    )
    prob = hist / (np.sum(hist) + 1e-10)
    fes_est = -kBT * np.log(prob + 1e-5)
    
    xc = 0.5 * (xedges[:-1] + xedges[1:])
    yc = 0.5 * (yedges[:-1] + yedges[1:])
    XC, YC = np.meshgrid(xc, yc)
    grid = torch.tensor(np.stack([XC.ravel(), YC.ravel()], axis=1), dtype=torch.float32)
    v_exact = potential_fn(grid).numpy().reshape(bins, bins).T
    
    mask = v_exact < -1.2
    fes_est_norm = fes_est - np.min(fes_est[mask])
    v_exact_norm = v_exact - np.min(v_exact[mask])
    return float(np.sqrt(np.mean((fes_est_norm[mask] - v_exact_norm[mask])**2)))


def calc_basin_masks(pts_torch, r_sq=0.45):
    """Returns boolean masks for Basins A, B, and C (device-safe)."""
    dev = pts_torch.device
    in_A = torch.sum((pts_torch - torch.tensor([-1.0, 1.0], device=dev))**2, dim=1) < r_sq
    in_B = torch.sum((pts_torch - torch.tensor([1.0, -0.5], device=dev))**2, dim=1) < r_sq
    in_C = torch.sum((pts_torch - torch.tensor([-0.5, -1.0], device=dev))**2, dim=1) < r_sq
    return in_A, in_B, in_C


def calc_basin_coverage(pts_torch):
    """Percentage of terminal particles occupying non-initial metastable Basins B or C."""
    _, in_B, in_C = calc_basin_masks(pts_torch)
    coverage = torch.mean((in_B | in_C).float()) * 100.0
    return float(coverage.item())
