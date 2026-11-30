"""
A-Block: Clifford Score Dynamics
2D and Direct-Sum 2K-D Clifford Geometric Algebra Cl(2,0) neural score matching,
measure-preserving non-reversible SDE samplers, and active form benchmarks.
"""

from .device import get_device
from .models import (
    CliffordScoreNet,
    MeasurePreservingCliffordNet,
    DirectSumCliffordNet,
    apply_clifford_rotor_dilator,
    apply_direct_sum_clifford_rotor_dilator,
)
from .potentials import (
    MolecularMultiWellPotential,
    MullerBrownPotential,
    AlanineDipeptideTorusPotential,
    GlyphPotential,
    build_glyph_potential,
)
from .samplers import (
    simulate_multiwell_ensemble,
    simulate_measure_preserving_sde,
)
from .training import train_score_model
from .metrics import (
    calc_sliced_w1,
    calc_torus_sliced_w1,
    calc_fes_rmse,
    calc_basin_masks,
    calc_basin_coverage,
)

__version__ = "1.1.0"

__all__ = [
    "get_device",
    "CliffordScoreNet",
    "MeasurePreservingCliffordNet",
    "DirectSumCliffordNet",
    "apply_clifford_rotor_dilator",
    "apply_direct_sum_clifford_rotor_dilator",
    "MolecularMultiWellPotential",
    "MullerBrownPotential",
    "AlanineDipeptideTorusPotential",
    "GlyphPotential",
    "build_glyph_potential",
    "simulate_multiwell_ensemble",
    "simulate_measure_preserving_sde",
    "train_score_model",
    "calc_sliced_w1",
    "calc_torus_sliced_w1",
    "calc_fes_rmse",
    "calc_basin_masks",
    "calc_basin_coverage",
]
