#!/usr/bin/env python3
"""
Post-ML4PS Analytical Benchmark:
Constant-sigma non-reversible Clifford Langevin dynamics with 2nd-order Heun
integration (no gradient clipping) on two synthetic 2D analytical potentials:
  1. Classic 2D Müller-Brown Potential (3 minima, 2 saddle points)
  2. Handcrafted Periodic 2D Ramachandran-Inspired Torus Potential (phi, psi) in [-pi, pi]^2
     (synthetic analytical surface, not an all-atom molecular dynamics simulation)

Note: This script evaluates analytical potentials with constant sigma (not a
DSM-trained MeasurePreservingCliffordNet). Single-seed timings are logged for
reference only and do not constitute a controlled timing or time-to-accuracy study.
"""

import os
import sys
import json
import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ablock.potentials import MullerBrownPotential, AlanineDipeptideTorusPotential
from ablock.samplers import simulate_measure_preserving_sde
from ablock.metrics import calc_sliced_w1, calc_torus_sliced_w1


def sample_exact_boltzmann_grid(potential, domain, num_samples, kBT, grid_n=120):
    (xmin, xmax), (ymin, ymax) = domain
    gx = torch.linspace(xmin, xmax, grid_n)
    gy = torch.linspace(ymin, ymax, grid_n)
    GX, GY = torch.meshgrid(gx, gy, indexing='ij')
    pts = torch.stack([GX.ravel(), GY.ravel()], dim=1)
    with torch.no_grad():
        v = potential(pts)
        v_shift = v - v.min()
        w = torch.exp(-v_shift / kBT)
        w = w / w.sum()
        idx = torch.multinomial(w, num_samples=num_samples, replacement=True)
    return pts[idx].numpy()


def run_benchmark_pair(
    name,
    potential,
    x_init,
    gt_particles,
    kBT,
    dt,
    num_steps,
    sigma_ablock,
    periodic=False,
    record_every=200,
):
    print(f"\n=== {name} (N={x_init.shape[0]}, T={num_steps}, dt={dt}, kBT={kBT}) ===")
    results = {}
    snaps_by_method = {}

    for label, sig in [
        ("Standard Langevin (sigma=0)", 0.0),
        (f"Constant-Rotor A-Block (sigma={sigma_ablock})", sigma_ablock),
    ]:
        torch.manual_seed(42)
        np.random.seed(42)
        x_final, snaps, elapsed = simulate_measure_preserving_sde(
            potential,
            x_init,
            sigma=sig,
            kappa=1.0,
            num_steps=num_steps,
            dt=dt,
            kBT=kBT,
            integrator='heun',
            periodic=periodic,
            record_every=record_every,
            max_grad_norm=None,
        )
        snaps_by_method[label] = snaps
        metric_fn = calc_torus_sliced_w1 if periodic else calc_sliced_w1
        w1_curve = {}
        for step, pts_np in sorted(snaps.items()):
            np.random.seed(123)
            w1_curve[int(step)] = round(metric_fn(pts_np, gt_particles), 4)

        results[label] = {
            "metric": "torus_sliced_w1" if periodic else "euclidean_sliced_w1",
            "final_w1": w1_curve[num_steps],
            "w1_curve": w1_curve,
            "elapsed_sec": round(elapsed, 3),
        }
        print(f"  {label:<45} | Final W1: {w1_curve[num_steps]:.4f} | Time: {elapsed:.2f}s")

    return results, snaps_by_method


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output")
    os.makedirs(out_dir, exist_ok=True)

    # 1. Müller-Brown (initialized in right minimum C: (0.623, 0.028), must cross to global min A)
    mb = MullerBrownPotential(scale=0.05)
    N_mb = 1500
    x0_mb = torch.tensor([[0.623, 0.028]]).repeat(N_mb, 1) + 0.08 * torch.randn(N_mb, 2)
    gt_mb = sample_exact_boltzmann_grid(mb, mb.domain, N_mb, kBT=1.2)
    res_mb, snaps_mb = run_benchmark_pair(
        "Müller-Brown Potential",
        mb,
        x0_mb,
        gt_mb,
        kBT=1.2,
        dt=0.002,
        num_steps=1500,
        sigma_ablock=2.5,
        periodic=False,
        record_every=150,
    )

    # 2. Alanine Dipeptide Torus (initialized in C7_eq (-1.4, 2.6), must mix across all 4 basins)
    ad = AlanineDipeptideTorusPotential()
    N_ad = 1500
    x0_ad = torch.tensor([[-1.40, 2.60]]).repeat(N_ad, 1) + 0.15 * torch.randn(N_ad, 2)
    gt_ad = sample_exact_boltzmann_grid(ad, ad.domain, N_ad, kBT=1.0)
    res_ad, snaps_ad = run_benchmark_pair(
        "Alanine Dipeptide (phi, psi) Torus",
        ad,
        x0_ad,
        gt_ad,
        kBT=1.0,
        dt=0.01,
        num_steps=1200,
        sigma_ablock=2.0,
        periodic=True,
        record_every=120,
    )

    all_res = {"muller_brown": res_mb, "alanine_dipeptide": res_ad}
    json_path = os.path.join(out_dir, "measure_preserving_benchmarks.json")
    with open(json_path, "w") as f:
        json.dump(all_res, f, indent=2)
    print(f"\nSaved benchmark results to {json_path}")

    # Plot W1(t) convergence curves side-by-side
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0), dpi=180)
    for ax, (title, ylabel, res) in zip(
        axes,
        [
            ("Müller–Brown Analytical Potential (Heun)", "Euclidean Sliced W1 (↓)", res_mb),
            ("Synthetic Periodic Torus Potential (Heun)", "Periodic Torus Sliced W1 (↓)", res_ad),
        ],
    ):
        for label, data in res.items():
            steps = sorted(data["w1_curve"].keys())
            vals = [data["w1_curve"][s] for s in steps]
            color = "#059669" if "A-Block" in label else "#475569"
            ls = "-" if "A-Block" in label else "--"
            ax.plot(steps, vals, marker="o", ms=4, lw=2.0, color=color, ls=ls, label=label)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Integration Step (t)")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8.5)
        ax.grid(alpha=0.3)

    fig_path = os.path.join(out_dir, "measure_preserving_benchmarks.png")
    plt.tight_layout()
    plt.savefig(fig_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Saved convergence figure to {fig_path}")


if __name__ == "__main__":
    main()
