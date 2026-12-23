"""Unit tests for L2 STL and classical decomposition."""

from pathlib import Path

import numpy as np

from src.datasets.loader import load_airpassengers
from src.models.decomposition import decompose_series


def test_stl_and_classical_decomposition_reconstruct_observed(tmp_path: Path) -> None:
    series = load_airpassengers(tmp_path / "air.csv")

    stl_res = decompose_series(series, method="stl", period=12)
    reconstructed_stl = stl_res.trend + stl_res.seasonal + stl_res.residual
    assert np.allclose(stl_res.observed.to_numpy(), reconstructed_stl.to_numpy(), atol=1e-6)

    cls_res = decompose_series(series, method="classical", model="multiplicative", period=12)
    reconstructed_cls = cls_res.trend * cls_res.seasonal * cls_res.residual
    assert np.allclose(cls_res.observed.to_numpy(), reconstructed_cls.to_numpy(), atol=1e-6)
