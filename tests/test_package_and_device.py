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
