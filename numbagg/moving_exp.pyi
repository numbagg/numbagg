from typing import SupportsIndex, TypeVar, overload

import numpy as np
from numpy.typing import NDArray

from numbagg.utils import AxisLike, FloatArray, IntegerArray

_T = TypeVar("_T", bound=FloatArray)
# Integer and bool input returns float64. Its overloads take a single axis, since
# `axis=()` returns the input itself.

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
