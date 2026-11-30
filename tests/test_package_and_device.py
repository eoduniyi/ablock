import torch
import ablock
from src.models import CliffordScoreNet as SrcCliffordScoreNet


def test_top_level_ablock_imports_and_shims():
    assert ablock.CliffordScoreNet is SrcCliffordScoreNet
    assert hasattr(ablock, "MeasurePreservingCliffordNet")
    assert hasattr(ablock, "DirectSumCliffordNet")
    assert hasattr(ablock, "MullerBrownPotential")
    assert hasattr(ablock, "AlanineDipeptideTorusPotential")
    assert hasattr(ablock, "simulate_measure_preserving_sde")


def test_device_helper_and_mps_or_cpu_execution():
    dev = ablock.get_device(prefer_mps=True)
    assert isinstance(dev, torch.device)

    pot = ablock.MolecularMultiWellPotential(device=dev)
    model = ablock.MeasurePreservingCliffordNet(hidden_dim=16).to(dev)
    x = torch.randn(16, 2, device=dev)

    v = pot(x)
    assert v.device.type == dev.type
    v_pred, sig, kap = model(x)
    assert v_pred.device.type == dev.type
    assert sig.device.type == dev.type
    assert kap.device.type == dev.type

    in_A, in_B, in_C = ablock.calc_basin_masks(x)
    assert in_A.device.type == dev.type
    assert in_B.device.type == dev.type
    assert in_C.device.type == dev.type

    # End-to-end sampler execution on the selected accelerator (MPS/CUDA/CPU)
    cliff_net = ablock.CliffordScoreNet(hidden_dim=16).to(dev)
    x_fin, traj, _, stats = ablock.simulate_multiwell_ensemble(
        "ablock", cliff_net, x, num_steps=6, dt=0.01
    )
    assert x_fin.device.type == dev.type
    assert len(traj) == 3
    assert "transitions_per_particle" in stats

    x_mp, snaps, _ = ablock.simulate_measure_preserving_sde(
        model, x, num_steps=6, dt=0.01, is_neural_model=True, record_every=3
    )
    assert x_mp.device.type == dev.type
    assert 6 in snaps
