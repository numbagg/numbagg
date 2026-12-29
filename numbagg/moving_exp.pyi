from typing import Any, SupportsIndex, TypeVar, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from numbagg.utils import AxisLike, FloatArray, IntegerArray

_T = TypeVar("_T", bound=FloatArray)
# Integer and bool input returns float64. Its overloads take a single axis, since
# `axis=()` returns the input itself.
# Any other array-like, such as a list, falls through to `Any`: the result's dtype
# depends on what `np.asarray` makes of it, and a pandas or xarray object comes back as
# its own type.

@overload
def move_exp_nancount(
    arr: _T,
    /,
    *,
    alpha: float | FloatArray,
    min_weight: float = 0,
    axis: AxisLike = -1,
) -> _T: ...
@overload
def move_exp_nancount(
    arr: IntegerArray,
    /,
    *,
    alpha: float | FloatArray,
    min_weight: float = 0,
    axis: SupportsIndex = -1,
) -> NDArray[np.float64]: ...
@overload
def move_exp_nancount(
    arr: ArrayLike,
    /,
    *,
    alpha: float | FloatArray,
    min_weight: float = 0,
    axis: AxisLike = -1,
) -> Any: ...
@overload
def move_exp_nanmean(
    arr: _T,
    /,
    *,
    alpha: float | FloatArray,
    min_weight: float = 0,
    axis: AxisLike = -1,
) -> _T: ...
@overload
def move_exp_nanmean(
    arr: IntegerArray,
    /,
    *,
    alpha: float | FloatArray,
    min_weight: float = 0,
    axis: SupportsIndex = -1,
) -> NDArray[np.float64]: ...
@overload
def move_exp_nanmean(
    arr: ArrayLike,
    /,
    *,
    alpha: float | FloatArray,
    min_weight: float = 0,
    axis: AxisLike = -1,
) -> Any: ...
@overload
def move_exp_nansum(
    arr: _T,
    /,
    *,
    alpha: float | FloatArray,
    min_weight: float = 0,
    axis: AxisLike = -1,
) -> _T: ...
@overload
def move_exp_nansum(
    arr: IntegerArray,
    /,
    *,
    alpha: float | FloatArray,
    min_weight: float = 0,
    axis: SupportsIndex = -1,
) -> NDArray[np.float64]: ...
@overload
def move_exp_nansum(
    arr: ArrayLike,
    /,
    *,
    alpha: float | FloatArray,
    min_weight: float = 0,
    axis: AxisLike = -1,
) -> Any: ...
@overload
def move_exp_nanvar(
    arr: _T,
    /,
    *,
    alpha: float | FloatArray,
    min_weight: float = 0,
    axis: AxisLike = -1,
) -> _T: ...
@overload
def move_exp_nanvar(
    arr: IntegerArray,
    /,
    *,
    alpha: float | FloatArray,
    min_weight: float = 0,
    axis: SupportsIndex = -1,
) -> NDArray[np.float64]: ...
@overload
def move_exp_nanvar(
    arr: ArrayLike,
    /,
    *,
    alpha: float | FloatArray,
    min_weight: float = 0,
    axis: AxisLike = -1,
) -> Any: ...
@overload
def move_exp_nanstd(
    arr: _T,
    /,
    *,
    alpha: float | FloatArray,
    min_weight: float = 0,
    axis: AxisLike = -1,
) -> _T: ...
@overload
def move_exp_nanstd(
    arr: IntegerArray,
    /,
    *,
    alpha: float | FloatArray,
    min_weight: float = 0,
    axis: SupportsIndex = -1,
) -> NDArray[np.float64]: ...
@overload
def move_exp_nanstd(
    arr: ArrayLike,
    /,
    *,
    alpha: float | FloatArray,
    min_weight: float = 0,
    axis: AxisLike = -1,
) -> Any: ...
@overload
def move_exp_nancov(
    a1: _T,
    a2: _T,
    /,
    *,
    alpha: float | FloatArray,
    min_weight: float = 0,
    axis: AxisLike = -1,
) -> _T: ...
@overload
def move_exp_nancov(
    a1: IntegerArray,
    a2: IntegerArray,
    /,
    *,
    alpha: float | FloatArray,
    min_weight: float = 0,
    axis: SupportsIndex = -1,
) -> NDArray[np.float64]: ...
@overload
def move_exp_nancov(
    a1: ArrayLike,
    a2: ArrayLike,
    /,
    *,
    alpha: float | FloatArray,
    min_weight: float = 0,
    axis: AxisLike = -1,
) -> Any: ...
@overload
def move_exp_nancorr(
    a1: _T,
    a2: _T,
    /,
    *,
    alpha: float | FloatArray,
    min_weight: float = 0,
    axis: AxisLike = -1,
) -> _T: ...
@overload
def move_exp_nancorr(
    a1: IntegerArray,
    a2: IntegerArray,
    /,
    *,
    alpha: float | FloatArray,
    min_weight: float = 0,
    axis: SupportsIndex = -1,
) -> NDArray[np.float64]: ...
@overload
def move_exp_nancorr(
    a1: ArrayLike,
    a2: ArrayLike,
    /,
    *,
    alpha: float | FloatArray,
    min_weight: float = 0,
    axis: AxisLike = -1,
) -> Any: ...
