import torch


def get_device(prefer_mps=True):
    """
    Returns the best available torch.device:
      1. CUDA GPU if available
      2. Apple Silicon MPS if available and prefer_mps=True
      3. CPU fallback
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if prefer_mps and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
