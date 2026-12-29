from typing import Any, SupportsIndex, TypeVar, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numbagg.moving_matrix import move_corrmatrix, move_covmatrix
from numbagg.utils import AxisLike, FloatArray, IntegerArray

__all__ = [
    "move_mean",
    "move_sum",
    "move_std",
    "move_var",
    "move_cov",
    "move_corr",
    "move_covmatrix",
    "move_corrmatrix",
]

_T = TypeVar("_T", bound=FloatArray)
# Integer and bool input returns float64. Its overloads take a single axis, since
# `axis=()` returns the input itself.
# Any other array-like, such as a list, falls through to `Any`: the result's dtype
# depends on what `np.asarray` makes of it, and a pandas or xarray object comes back as
# its own type.

@overload
def move_mean(
    arr: _T,
    /,
    *,
    window: int,
    min_count: int | None = None,
    axis: AxisLike = -1,
) -> _T: ...
@overload
def move_mean(
    arr: IntegerArray,
    /,
    *,
    window: int,
    min_count: int | None = None,
    axis: SupportsIndex = -1,
) -> NDArray[np.float64]: ...
@overload
def move_mean(
    arr: ArrayLike,
    /,
    *,
    window: int,
    min_count: int | None = None,
    axis: AxisLike = -1,
) -> Any: ...
@overload
def move_sum(
    arr: _T,
    /,
    *,
    window: int,
    min_count: int | None = None,
    axis: AxisLike = -1,
) -> _T: ...
@overload
def move_sum(
    arr: IntegerArray,
    /,
    *,
    window: int,
    min_count: int | None = None,
    axis: SupportsIndex = -1,
) -> NDArray[np.float64]: ...
@overload
def move_sum(
    arr: ArrayLike,
    /,
    *,
    window: int,
    min_count: int | None = None,
    axis: AxisLike = -1,
) -> Any: ...
@overload
def move_std(
    arr: _T,
    /,
    *,
    window: int,
    min_count: int | None = None,
    axis: AxisLike = -1,
) -> _T: ...
@overload
def move_std(
    arr: IntegerArray,
    /,
    *,
    window: int,
    min_count: int | None = None,
    axis: SupportsIndex = -1,
) -> NDArray[np.float64]: ...
@overload
def move_std(
    arr: ArrayLike,
    /,
    *,
    window: int,
    min_count: int | None = None,
    axis: AxisLike = -1,
) -> Any: ...
@overload
def move_var(
    arr: _T,
    /,
    *,
    window: int,
    min_count: int | None = None,
    axis: AxisLike = -1,
) -> _T: ...
@overload
def move_var(
    arr: IntegerArray,
    /,
    *,
    window: int,
    min_count: int | None = None,
    axis: SupportsIndex = -1,
) -> NDArray[np.float64]: ...
@overload
def move_var(
    arr: ArrayLike,
    /,
    *,
    window: int,
    min_count: int | None = None,
    axis: AxisLike = -1,
) -> Any: ...
@overload
def move_cov(
    a: _T,
    b: _T,
    /,
    *,
    window: int,
    min_count: int | None = None,
    axis: AxisLike = -1,
) -> _T: ...
@overload
def move_cov(
    a: IntegerArray,
    b: IntegerArray,
    /,
    *,
    window: int,
    min_count: int | None = None,
    axis: SupportsIndex = -1,
) -> NDArray[np.float64]: ...
@overload
def move_cov(
    a: ArrayLike,
    b: ArrayLike,
    /,
    *,
    window: int,
    min_count: int | None = None,
    axis: AxisLike = -1,
) -> Any: ...
@overload
def move_corr(
    a: _T,
    b: _T,
    /,
    *,
    window: int,
    min_count: int | None = None,
    axis: AxisLike = -1,
) -> _T: ...
@overload
def move_corr(
    a: IntegerArray,
    b: IntegerArray,
    /,
    *,
    window: int,
    min_count: int | None = None,
    axis: SupportsIndex = -1,
) -> NDArray[np.float64]: ...
@overload
def move_corr(
    a: ArrayLike,
    b: ArrayLike,
    /,
    *,
    window: int,
    min_count: int | None = None,
    axis: AxisLike = -1,
) -> Any: ...
