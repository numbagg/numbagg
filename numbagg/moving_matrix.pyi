import numpy as np
from numpy.typing import ArrayLike

from numbagg.utils import FloatArray

__all__ = [
    "move_corrmatrix",
    "move_covmatrix",
    "move_exp_nancorrmatrix",
    "move_exp_nancovmatrix",
]

def move_corrmatrix(
    a: ArrayLike,
    window: int,
    min_count: int | None = None,
    **kwargs,
) -> np.ndarray: ...
def move_covmatrix(
    a: ArrayLike,
    window: int,
    min_count: int | None = None,
    **kwargs,
) -> np.ndarray: ...
def move_exp_nancorrmatrix(
    a: ArrayLike,
    alpha: float | FloatArray,
    min_weight: float = 0,
    **kwargs,
) -> np.ndarray: ...
def move_exp_nancovmatrix(
    a: ArrayLike,
    alpha: float | FloatArray,
    min_weight: float = 0,
    **kwargs,
) -> np.ndarray: ...
