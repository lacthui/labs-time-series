"""Global random seed management and deterministic runtime configuration."""

import os
import random


def set_global_seed(seed: int = 42, deterministic: bool = True) -> int:
    """Set random seeds across Python, NumPy, and PyTorch (when installed).

    Args:
        seed: Non-negative integer seed value.
        deterministic: Whether to enable deterministic PyTorch backend flags.

    Returns:
        The seed integer that was configured.
    """
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except Exception:
                pass
    except ImportError:
        pass

    return seed
