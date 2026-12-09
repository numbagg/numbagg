from __future__ import annotations

import abc
import functools
import importlib
import inspect
import logging
import os
import sys
import threading
import warnings
from collections.abc import Callable, Iterable
from functools import cache, cached_property
from typing import Any, Literal, TypeVar, cast

import numba
import numpy as np
from numba.core.types import Type
from numba.np.numpy_support import as_dtype
from numba.np.ufunc.gufunc import GUFunc
from numpy.typing import NDArray

from numbagg.utils import (
    AxisLike,
    FloatArray,
    NumbaTypes,
    NumericArrayT,
    Targets,
    move_axes,
    normalize_axis,
)

from .transform import rewrite_ndreduce

logger = logging.getLogger(__name__)


def _set_fast_math() -> set[str] | bool:
    """
    If "NUMBAGG_FASTMATH" is set to True, enable fastmath optimizations.

    We exclude the "no nans" and "no infs" flags.
    see https://llvm.org/docs/LangRef.html#fast-math-flags
    """
    if os.getenv("NUMBAGG_FASTMATH", "False").lower() in ("true", "1", "t"):
        warnings.warn(
            "Fastmath optimizations are enabled in numbagg. "
            "This may result in different results than numpy due to reduced precision.",
            UserWarning,
        )
        return {"nsz", "arcp", "contract", "afn", "reassoc"}
    else:
        return False


def _set_cache() -> bool:
    """https://github.com/numba/numba/issues/4807"""
    if os.getenv("NUMBAGG_CACHE", "False").lower() in ("true", "1", "t"):
        warnings.warn(
            "Numba caching is enabled in numbagg. "
            "This will likely cause segfaults when used with multiprocessing. "
            "See https://github.com/numba/numba/issues/4807",
            UserWarning,
        )
        return True
    else:
        return False


_ALPHABET = "abcdefghijkmnopqrstuvwxyz"
_FASTMATH = _set_fast_math()
_ENABLE_CACHE = _set_cache()


def ndim(arg: Type) -> int:
    return getattr(arg, "ndim", 0)


def _gufunc_arg_str(arg: Type) -> str:
    return f"({','.join(_ALPHABET[: ndim(arg)])})"


def gufunc_string_signature(
    numba_args: NumbaTypes, *, returns_scalar: bool = False
) -> str:
    """Convert a tuple of numba types into a numpy gufunc signature.

    The last type is used as output argument.

    Example:

    >>> from numba import float64
    >>> gufunc_string_signature((float64[:], float64))
    '(a)->()'
    """
    return (
        ",".join(map(_gufunc_arg_str, numba_args[:-1]))
        + "->"
        + ("()" if returns_scalar else _gufunc_arg_str(numba_args[-1]))
    )


T = TypeVar("T", bound="NumbaBase")


class NumbaBase:
    func: Callable[..., Any]
    signature: Any

    def __init__(
        self, func: Callable[..., Any], supports_parallel: bool = True
    ) -> None:
        self.func = func

        self.cache: bool = _ENABLE_CACHE
        self.supports_parallel: bool = supports_parallel
        self._target_cpu: bool = not supports_parallel
        functools.wraps(func)(self)
        # Override the signature from functools.wraps with the actual public API
        self.__signature__ = inspect.signature(self.__call__)

    def __repr__(self) -> str:
        return f"numbagg.{self.__name__}"  # ty:ignore[missing-attribute]

    @classmethod
    def wrap(cls: type[T], *args, **kwargs) -> Callable[..., T]:
        """
        Decorate a function
        """
        return lambda func: cls(func, *args, **kwargs)

    def __call__(self, *args, **kwargs):
        raise NotImplementedError

    @property
    def target(self) -> Targets:
        if self._target_cpu:
            return "cpu"
        else:
            if _is_in_unsafe_thread_pool():
                logger.debug(
                    "Numbagg detected that we're in a thread pool with workqueue threading. "
                    "As a result, we're turning off parallel support to ensure numba doesn't abort. "
                    "This will result in lower performance on parallelizable arrays on multi-core systems. "
                    "To enable parallel support, run outside a multithreading context, or install TBB or OpenMP. "
                    "Numbagg won't re-check on every call — restart your python session to reset the check. "
                    "For more details, check out https://numba.readthedocs.io/en/stable/developer/threading_implementation.html#caveats"
                )
                self._target_cpu = True
                return "cpu"
            else:
                return "parallel"

    @cache
    def gufunc(self, *, target: Targets) -> GUFunc:
        gufunc_sig: str = gufunc_string_signature(self.signature[0])
        vectorize: Callable[..., GUFunc | Any] = numba.guvectorize(
            self.signature,
            gufunc_sig,
            nopython=True,
            target=target,
            cache=self.cache,
            fastmath=_FASTMATH,
        )
        return vectorize(self.func)


class NumbaBaseSimple(NumbaBase, metaclass=abc.ABCMeta):
    """
    Decorators which don't do any rewriting and all operands share core dims (all except
    the reduction functions + quantiles)
    """

    signature: list[NumbaTypes]

    def __init__(
        self,
        func: Callable[..., Any],
        signature: list[NumbaTypes],
        supports_parallel: bool = True,
    ) -> None:
        for sig in signature:
            if not isinstance(sig, tuple):
                raise TypeError(
                    f"signatures for {self.__class__} must be tuples: {signature}"
                )
        self.signature = signature
        super().__init__(func=func, supports_parallel=supports_parallel)


class ndaggregate(NumbaBaseSimple):
    """
    The decorator for simple aggregations.

    This is the "new" form of `ndreduce`.
    """

    def __init__(
        self,
        func: Callable[..., Any],
        signature: list[NumbaTypes],
        supports_parallel: bool = True,
        supports_ddof: bool = False,
    ) -> None:
        self.supports_ddof: bool = supports_ddof
        super().__init__(func, signature, supports_parallel)
        # Remove ddof from signature for functions that don't support it
        if not supports_ddof:
            params = [
                p for p in self.__signature__.parameters.values() if p.name != "ddof"
            ]
            self.__signature__ = self.__signature__.replace(parameters=params)

    def _optimize_axis_order(
        self, arr: np.ndarray, axes: tuple[int, ...]
    ) -> tuple[int, ...]:
        """
        Optimize the order of axes to reduce for better memory access patterns.

        Uses stride-based ordering which works for all array layouts:
        C-contiguous, F-contiguous, transposed, sliced, or any view.
        """
        if len(axes) <= 1:
            return axes

        # Get strides for the specified axes
        axis_strides = [arr.strides[ax] for ax in axes]

        # Sort axes by stride size (largest first)
        # Larger strides = bigger jumps in memory = process first for better cache usage
        sorted_indices = np.argsort(axis_strides)[::-1]
        return tuple(axes[i] for i in sorted_indices)

    def __call__(
        self,
        *arrays: FloatArray,
        ddof: int = 1,
        axis: AxisLike | None = None,
    ):
        if axis is None:
            axis = tuple(range(arrays[0].ndim))
        else:
            axis = normalize_axis(axis)

        # Optimize axis order based on memory layout for better performance
        axis = self._optimize_axis_order(arrays[0], axis)

        if not all(isinstance(a, np.ndarray) for a in arrays):
            raise TypeError(
                f"All positional arguments to {self} must be arrays: {arrays}"
            )

        arrays = tuple(move_axes(a, axis) for a in arrays)

        if self.supports_ddof:
            return self.gufunc(target=self.target)(*arrays, ddof, axis=-1)
        else:
            return self.gufunc(target=self.target)(*arrays, axis=-1)

    @cache
    def gufunc(self, *, target: Targets):
        # The difference from the parent is `returns_scalar=True`. This is not elegant,
        # but we'll move to dynamic signatures once numba supports them.
        gufunc_sig: str = gufunc_string_signature(
            self.signature[0], returns_scalar=True
        )
        vectorize: Callable[..., GUFunc | Any] = numba.guvectorize(
            self.signature,
            gufunc_sig,
            nopython=True,
            target=target,
            cache=self.cache,
            fastmath=_FASTMATH,
        )
        return vectorize(self.func)


def _normalize_min_count(window: int, min_count: int | None) -> int:
    """Resolve and validate `min_count` against `window` for a moving function.

    A `min_count` above `window` is unsatisfiable — no window ever holds that many
    values, so every output value would be NaN. pandas and bottleneck both reject it
    rather than return that array, and a caller reads an all-NaN result as data, not
    as an argument error.
    """
    if min_count is None:
        return window
    if min_count < 0:
        raise ValueError(f"min_count must be positive: {min_count}")
    if min_count > window:
        raise ValueError(
            f"min_count ({min_count}) cannot be greater than window ({window})"
        )
    return min_count


class ndmove(NumbaBaseSimple):
    """Create an N-dimensional moving window function along one dimension.

    Functions should accept arguments for the input array, a window
    size and the output array.

    For example, to write a simplified (and naively implemented) moving window
    sum::

        @ndmove([
            (float64[:], int64, int64, float64[:]),
        ])
        def move_sum(a, window, min_count, out):
            for i in range(a.size):
                for j in range(window):
                    if i - j > min_count:
                        out[i] += a[i - j]
    """

    def __call__(
        self,
        *arr: FloatArray,
        window: int,
        min_count: int | None = None,
        axis: AxisLike = -1,
        **kwargs,
    ) -> FloatArray:
        min_count = _normalize_min_count(window, min_count)

        # If an empty axis is passed, there's no window to move along, so we return
        # the original array.
        # Ref https://github.com/pydata/xarray/pull/5178/files#r616168398
        axis_tuple = normalize_axis(axis)
        if not axis_tuple:
            if len(arr) > 1:
                raise ValueError(
                    "`axis` cannot be empty when passing more than one array; since we default to returning the input."
                )
            return arr[0]
        elif len(axis_tuple) > 1:
            raise ValueError(f"only one axis can be passed to {self.func}; got {axis}")
        (axis,) = axis_tuple
        if not 0 < window <= arr[0].shape[axis]:
            raise ValueError(f"window not in valid range: {window}")
        gufunc = self.gufunc(target=self.target)
        # TODO: moving window functions raise warnings here for the default test
        # fixtures; I can't figure out where it's coming from, and can't reproduce it
        # locally. So I'm ignoring so that we can still raise errors on other
        # warnings.
        with np.errstate(invalid="ignore"):
            return gufunc(*arr, window, min_count, axis=axis, **kwargs)


class ndmoveexp(NumbaBaseSimple):
    """
    Exponential moving window function.

    `alpha` supports either:
    - a scalar (similar to pandas), including a 0-d array
    - a 1D array with the same length as the core dimension on the main array(s)
    - an ND array with the same shape as the main array(s)

    If a scalar is passed, the same alpha is used to decay each value. Passing an array
    allows decaying values different amounts.

    The function is designed for alpha values between 0 and 1 inclusive. A value of 0
    decays the whole value such that `moving_exp_sum` returns the input. A value of 1
    doesn't decay at all, such that `moving_exp_sum` is equivalent to an accumulating
    sum. The function doesn't proactively check for valid values.

    """

    def __call__(
        self,
        *arr: FloatArray,
        alpha: float | FloatArray,
        min_weight: float = 0,
        axis: AxisLike = -1,
        **kwargs,
    ) -> FloatArray:
        # If an empty axis is passed, there's no window to move along, so we return
        # the original array.
        # Ref https://github.com/pydata/xarray/pull/5178/files#r616168398
        axis_tuple = normalize_axis(axis)
        if not axis_tuple:
            if len(arr) > 1:
                raise ValueError(
                    "`axis` cannot be empty when passing more than one array; since we default to returning the input."
                )
            return arr[0]
        if len(axis_tuple) > 1:
            raise ValueError(f"Only one axis can be passed to {self.func}; got {axis}")
        (axis,) = axis_tuple

        # `alpha` and `min_weight` parameterize the decay; like `window` on the
        # windowed functions they describe the operation rather than the data, so
        # they shouldn't decide the output dtype. But both reach the gufunc as full
        # operands, so a float64 one — which is what `np.broadcast_to` on a Python
        # float, `np.full(n, 0.2)` and `np.float64(0.5)` all are — selects the
        # float64 loop and returns float64 even for float32 input, unlike every
        # non-exponential moving function. Materialize both in the dtype the input
        # arrays themselves promote to. Promoting the dtypes rather than the arrays
        # keeps a non-array input failing on `arr` itself. `np.asarray` rather than
        # `float` on `min_weight` because it's the cast we need and nothing more:
        # `min_weight` has no core dimension, so an array of it broadcasts over the
        # leading dimensions, and `float` would newly reject that.
        dtype = np.result_type(*(a.dtype for a in arr), np.float32)
        min_weight_arr = np.asarray(min_weight, dtype=dtype)

        # A 0-d array is a scalar, as it is to numpy.
        if not isinstance(alpha, np.ndarray) or alpha.ndim == 0:
            alpha = np.broadcast_to(np.asarray(alpha, dtype=dtype), arr[0].shape[axis])
            alpha_axis = -1
        else:
            alpha = alpha.astype(dtype, copy=False)
            alpha_axis = -1 if alpha.ndim == 1 else axis

        # Axes is `axis` for each array (most often just one array), and then either
        # `-1` or `axis` for alphas, depending on whether a full array was passed or not.
        # Then `()` for the min_weight, and `axis` for the output
        axes = [axis for _ in range(len(arr))] + [alpha_axis, (), axis]
        # For the sake of speed, we ignore divide-by-zero and NaN warnings, and test for
        # their correct handling in our tests.
        with np.errstate(invalid="ignore", divide="ignore"):
            gufunc = self.gufunc(target=self.target)
            return gufunc(*arr, alpha, min_weight_arr, axes=axes, **kwargs)


class ndfill(NumbaBase):
    """Dynamic compilation fill decorator - compiles on-demand based on input dtype."""

    def __init__(
        self,
        func: Callable[..., Any],
        **kwargs,
    ) -> None:
        super().__init__(func=func, **kwargs)

    @cache
    def gufunc(self, dtype: np.dtype, *, target: Targets) -> GUFunc:
        """
        Dynamically compile a gufunc for the given dtype.
        This method is cached, so each dtype is only compiled once.
        """
        # Convert numpy dtype to numba type
        numba_type = numba.from_dtype(dtype)

        # For fill functions: (array, limit) -> out_array
        # The limit parameter type depends on the array type
        if np.issubdtype(dtype, np.integer):
            # For integer arrays, use matching integer type for limit
            if dtype == np.int32:
                limit_type = numba.int32
            else:
                limit_type = numba.int64
        else:
            # For float arrays, use int64 for limit (more general)
            limit_type = numba.int64

        signature = [(numba_type[:], limit_type, numba_type[:])]

        # Generate gufunc signature string: "(n),()->(n)"
        gufunc_sig = "(n),()->(n)"

        # Compile the function with numba.guvectorize
        vectorize = numba.guvectorize(
            signature,
            gufunc_sig,
            nopython=True,
            target=target,
            cache=self.cache,
            fastmath=_FASTMATH,
        )

        return vectorize(self.func)

    def __call__(
        self,
        arr: NumericArrayT,
        *,
        limit: None | int = None,
        axis: AxisLike = -1,
        **kwargs,
    ) -> NumericArrayT:
        """Call the dynamically compiled function."""
        # Filling runs along a single axis, in any spelling `normalize_axis` accepts.
        axis_tuple = normalize_axis(axis)
        if len(axis_tuple) != 1:
            raise ValueError(
                f"exactly one axis can be passed to {self.func}; got {axis}"
            )
        (axis,) = axis_tuple

        if limit is None:
            limit = arr.shape[axis]
        if limit < 0:
            raise ValueError(f"`limit` must be positive: {limit}")

        # Check if dtype is supported (numeric types only)
        if not np.issubdtype(arr.dtype, np.number):
            raise TypeError(f"Unsupported dtype for fill operation: {arr.dtype}")

        # Get or compile the gufunc for this dtype
        gufunc = self.gufunc(arr.dtype, target=self.target)

        # Call the compiled function
        return gufunc(arr, limit, axis=axis, **kwargs)


class groupndreduce(NumbaBase):
    """Create an N-dimensional grouped aggregation function.

    This decorator supports three axis modes that determine how labels are shaped
    relative to values:

    1. ``axis=int`` (a single axis in any spelling numpy accepts, such as
       ``np.int64(-1)``): Labels are 1D with length ``values.shape[axis]``.
       The specified axis is reduced, other dimensions are preserved.
       This is the most common case, used by xarray/flox.

    2. ``axis=tuple`` (or any other sequence of ints): Labels have shape matching
       the specified axes. E.g., ``axis=(1, 2)`` with values ``(time, lat, lon)``
       requires labels of shape ``(lat, lon)``. Multiple axes are reduced together.

    3. ``axis=None``: Labels must have the same shape as values.
       The entire array is treated as flat for grouping purposes.
       Useful for scipy.ndimage-style labeled region operations.

    Note: xarray/flox always uses ``axis=-1`` after flattening any multi-dimensional
    groupby into a single dimension. The ``axis=tuple`` and ``axis=None`` modes
    exist for direct numbagg users doing element-wise grouping (e.g., image
    segmentation, spatial analysis with labeled regions).

    Implementation requirement: The wrapped function receives values and labels
    with ``core_ndim`` dimensions (1 for ``axis=int``, ``len(axis)`` for tuple,
    ``values.ndim`` for None). Functions must iterate using ``np.ndindex(values.shape)``
    to correctly handle all dimensionality modes.
    """

    def __init__(
        self,
        func: Callable[..., Any],
        *,
        supports_ddof: bool = False,
        supports_bool: bool = True,
        supports_ints: bool = True,
    ) -> None:
        self.supports_bool: bool = supports_bool
        self.supports_ints: bool = supports_ints
        self.supports_ddof: bool = supports_ddof
        self.func = func
        super().__init__(func=func)

    @cache
    def gufunc(self, core_ndim, values_dtype, labels_dtype, *, target: Targets):
        values_type = numba.from_dtype(values_dtype)
        labels_type = numba.from_dtype(labels_dtype)

        slices = (slice(None),) * core_ndim
        if self.supports_ddof:
            numba_sig: list[NumbaTypes] = [
                (values_type[slices], labels_type[slices], numba.int64, values_type[:])
            ]
            gufunc_sig = f"{','.join(2 * [_gufunc_arg_str(numba_sig[0][0])])},(),(z)"
        else:
            numba_sig = [(values_type[slices], labels_type[slices], values_type[:])]
            gufunc_sig = f"{','.join(2 * [_gufunc_arg_str(numba_sig[0][0])])},(z)"

        vectorize: Callable[..., GUFunc | Any] = numba.guvectorize(
            numba_sig,
            gufunc_sig,
            nopython=True,
            target=target,
            cache=self.cache,
            fastmath=_FASTMATH,
        )
        return vectorize(self.func)

    def __call__(
        self,
        values: NDArray[Any],
        labels: NDArray[Any],
        *,
        ddof: int = 1,
        num_labels: int | None = None,
        axis: AxisLike | None = None,
    ):
        values = np.asarray(values)
        labels = np.asarray(labels)

        if labels.dtype.kind not in "i":
            raise TypeError(
                "labels must be an integer array; it's expected to have already been factorized with a function such as `pd.factorize`"
            )

        # We need to be careful that we don't overflow `counts` in the grouping
        # function. So the labels need to be a big enough integer type to hold the
        # maximum possible count, since we generate the counts array based on the labels
        # dtype. (We're over-estimating a bit here, because `values` might be over
        # multiple dimensions, we could refine it down; would need to consider for
        # axis being None or a tuple, though.)
        if np.iinfo(labels.dtype).max < values.size:
            # The dtype has to stay signed: negative labels mean "not in any group", so
            # widening into an unsigned dtype would turn them into huge positive labels.
            dtype = next(
                np.dtype(candidate)
                for candidate in (np.int16, np.int32, np.int64)
                if np.iinfo(candidate).max >= values.size
            )
            logger.debug(
                f"values' size {values.size} is greater than the max of {labels.dtype}. "
                f"We're casting the labels array to a larger dtype {dtype} to avoid the risk of overflow. "
                "It would be possible to implement this differently, so if the copy is a memory or "
                "performance issue, please raise an issue in numbagg, and we can "
                "consider approaches to avoid this."
            )
            labels = labels.astype(dtype)

        if values.dtype == np.bool_:
            if not self.supports_bool:
                func_name = getattr(self.func, "__name__", "<unknown>")
                raise TypeError(
                    f"{func_name} does not support boolean input. "
                    "Convert to a numeric type first."
                )
            values = values.astype(np.int32)

        # `int` so that a label at the dtype's maximum doesn't overflow the add. Empty
        # labels observe no group, so they stand in for a largest label of -1 rather
        # than tripping `np.max`'s zero-size error.
        max_label = int(np.max(labels)) if labels.size else -1
        if num_labels is None:
            num_labels = max_label + 1
        else:
            # The grouped functions index `out[label]` directly, and numba's nopython
            # mode adds no bounds check, so a label at or past `num_labels` writes
            # past the end of the result array. That corrupts unrelated memory and
            # still returns, so the caller sees a plausible-looking wrong answer
            # rather than an error. The max above is what makes it detectable.
            if max_label >= num_labels:
                raise ValueError(
                    f"num_labels ({num_labels}) must be greater than the largest "
                    f"label ({max_label})"
                )

        target = self.target

        # Use a float type when the function doesn't support the input type.
        if not self.supports_ints and np.issubdtype(values.dtype, np.integer):
            values_dtype = np.dtype(np.float64)
            result_dtype: np.dtype = np.dtype(np.float64)
        else:
            values_dtype = values.dtype
            result_dtype = values.dtype

        if axis is None:
            if values.shape != labels.shape:
                raise ValueError(
                    "axis required if values and labels have different "
                    f"shapes: {values.shape} vs {labels.shape}"
                )
            gufunc = self.gufunc(
                core_ndim=values.ndim,
                values_dtype=values_dtype,
                labels_dtype=labels.dtype,
                target=target,
            )
        else:
            axis = normalize_axis(axis)
            values_shape = tuple(values.shape[ax] for ax in axis)
            if labels.shape != values_shape:
                raise ValueError(
                    "values must have same shape along axis as labels: "
                    f"{values_shape} vs {labels.shape}"
                )
            values = np.moveaxis(values, axis, range(-len(axis), 0, 1))
            gufunc = self.gufunc(
                core_ndim=len(axis),
                values_dtype=values_dtype,
                labels_dtype=labels.dtype,
                target=target,
            )

        broadcast_ndim: int = values.ndim - labels.ndim
        broadcast_shape: tuple[int, ...] = values.shape[:broadcast_ndim]
        # Different functions initialize with different values — e.g. `sum` uses 0,
        # while `prod` uses 1. So we don't initialize with a value here, and instead
        # rely on the function to do so.
        result = np.empty(broadcast_shape + (num_labels,), result_dtype)
        args: tuple = (values, labels)

        if self.supports_ddof:
            args += (ddof,)
        args += (result,)

        gufunc(*args)
        return result


class ndmatrix(NumbaBase):
    """
    Decorator for functions that produce matrix outputs.

    These functions take an array and produce a square matrix output
    (e.g., correlation matrix, covariance matrix).

    Broadcasting and Dimension Conventions:
    - Core dimensions: `(n, m) -> (n, n)` where n=variables, m=observations
    - Conceptual: The observations dimension (last) gets reduced through aggregation,
      and an additional variables dimension is added at the end to form the n×n matrix
    - Broadcasting: Works with arbitrary leading dimensions

    Examples:
    - 2D input `(3, 100)` -> output `(3, 3)`
    - 3D input `(batch=2, vars=3, obs=100)` -> output `(2, 3, 3)`
    - 4D input `(2, 5, 3, 100)` -> output `(2, 5, 3, 3)`

    This provides an advantage over NumPy's `corrcoef`/`cov` which only
    support 2D input. NumBagg functions broadcast over arbitrary leading dimensions,
    allowing efficient computation on batched data.
    """

    def __init__(
        self,
        func: Callable,
        signature: tuple[list[tuple], str],
        **kwargs,
    ):
        self.signature = signature
        super().__init__(func, **kwargs)

    def __call__(
        self,
        a: np.ndarray,
        **kwargs,
    ):
        # Require at least 2D input
        if a.ndim < 2:
            func_name = getattr(self.func, "__name__", "<unknown>")
            raise ValueError(
                f"{func_name} requires at least a 2D array with shape (..., vars, obs). "
                "For 1D arrays, use nanvar for variance calculations."
            )

        # Static matrix functions use fixed convention: (..., vars, obs) -> (..., vars, vars)
        # No axis parameter - dimensions are fixed for consistency
        # vars_axis=-2, obs_axis=-1 (obs gets reduced by gufunc)

        gufunc = self.gufunc(target=self.target)
        # axes specifies which axes contain the core dimensions
        # For our signature "(vars,obs)->(vars,vars)":
        # - Input has 2 core dims: second-to-last (vars) and last (obs)
        # - Output has 2 core dims: last two dimensions (vars,vars)
        result = gufunc(a, axes=[(-2, -1), (-2, -1)], **kwargs)

        return result

    @cache
    def gufunc(self, *, target):
        vectorize = numba.guvectorize(
            *self.signature,
            nopython=True,
            target=target,
            cache=self.cache,
            fastmath=_FASTMATH,
        )
        return vectorize(self.func)


class ndmovematrix(NumbaBase):
    """Create moving window matrix functions.

    These functions take a 2D array and produce a 3D array of matrices
    for each window position (e.g., moving correlation/covariance matrices).

    Broadcasting and Dimension Conventions:
    - Core dimensions: `(m, n), (), () -> (m, n, n)` where m=observations, n=variables.
      Note this is observations-first, the opposite of the variables-first order that
      the static `ndmatrix` functions take.
    - Conceptual: The observations dimension is preserved and becomes the time axis,
      with n×n variable matrices added at the end for each time point
    - Broadcasting: Works with arbitrary leading dimensions

    Examples:
    - 2D input `(100, 3)` -> output `(100, 3, 3)` - matrix at each time
    - 3D input `(batch=2, obs=100, vars=3)` -> output `(2, 100, 3, 3)`
    - 4D input `(2, 5, 100, 3)` -> output `(2, 5, 100, 3, 3)`

    Each time step contains a matrix computed from the rolling window ending at that time.
    """

    def __init__(
        self,
        func: Callable,
        signature: tuple[list[tuple], str],
        **kwargs,
    ):
        self.signature = signature
        super().__init__(func, **kwargs)

    def __call__(
        self,
        a: np.ndarray,
        window: int,
        min_count: int | None = None,
        **kwargs,
    ):
        a = np.asarray(a)

        if a.ndim < 2:
            func_name = getattr(self.func, "__name__", "<unknown>")
            raise ValueError(
                f"{func_name} requires at least a 2D array with shape (..., obs, vars)."
            )

        min_count = _normalize_min_count(window, min_count)

        # Moving matrix functions use fixed convention: (..., obs, vars) -> (..., obs, vars, vars)
        # No axis parameter - dimensions are fixed for consistency
        # obs_axis=-2 (preserved as time dimension), vars_axis=-1 (duplicated to matrix dims)

        # Check window size against observations dimension (second-to-last)
        if not 0 < window <= a.shape[-2]:
            raise ValueError(f"window not in valid range: {window}")

        gufunc = self.gufunc(target=self.target)
        return gufunc(a, window, min_count, **kwargs)

    @cache
    def gufunc(self, *, target):
        vectorize = numba.guvectorize(
            *self.signature,
            nopython=True,
            target=target,
            cache=self.cache,
            fastmath=_FASTMATH,
        )
        return vectorize(self.func)


class ndquantile(NumbaBase):
    def __init__(
        self,
        func: Callable[..., Any],
        signature: tuple[NumbaTypes, str],
        **kwargs,
    ) -> None:
        self.signature = signature
        super().__init__(func, **kwargs)

    def __call__(
        self,
        a: NDArray[np.float64],
        quantiles: float | Iterable[float],
        axis: AxisLike | None = None,
        **kwargs,
    ) -> NDArray[np.float64]:
        # Gufunc doesn't support a 0-len dimension for quantiles, so we need to make and
        # then remove a dummy axis. A 0-d array counts as a scalar, as in numpy.
        quantiles = np.asarray(quantiles)
        squeeze = quantiles.ndim == 0
        quantiles = np.atleast_1d(quantiles)

        # Written so that a NaN quantile fails the check, rather than passing both of
        # `< 0` and `> 1`.
        if not np.all((quantiles >= 0) & (quantiles <= 1)):
            raise ValueError(
                f"quantiles must be in the range [0, 1], inclusive. Got {quantiles}."
            )

        if axis is None:
            axis = tuple(range(a.ndim))
        else:
            axis = normalize_axis(axis)

        a = move_axes(a, axis)

        # - 1st array is our input; we've moved the axes to the final axis.
        # - 2nd is the quantiles array, and is always only a single axis.
        # - 3rd array is the result array, and returns a final axis for quantiles.
        axes: list[int] = [-1, -1, -1]

        gufunc = self.gufunc(target=self.target)
        # TODO: `nanquantile` raises a warning here for the default test
        # fixture; I can't figure out where it's coming from, and can't reproduce it
        # locally. So I'm ignoring so that we can still raise errors on other
        # warnings.
        func_name = getattr(self.func, "__name__", "")
        if func_name in ["nanquantile"]:
            warn: Literal["ignore", "warn"] = "ignore"
        else:
            warn = "warn"

        with np.errstate(invalid=warn):
            result = gufunc(a, quantiles, axes=axes, **kwargs)

        # numpy returns quantiles as the first axis, so we move ours to that position too
        result = np.moveaxis(result, -1, 0)
        if squeeze:
            result = result.squeeze(axis=0)

        return result

    @cache
    def gufunc(self, *, target: Targets):
        # We don't use `NumbaBaseSimple`'s here, because we need to specify different
        # core axes for the two inputs, which it doesn't support.

        vectorize: Callable[..., GUFunc | Any] = numba.guvectorize(
            # For nanquantile, `self.signature` is a tuple of both the "`float64`" and
            # the "`(n),(m)->(m)`" parts, because it has different core dims for its
            # operands, so doesn't work with the standard `gufunc_string_signature`
            # function.
            *self.signature,
            nopython=True,
            target=target,
            cache=self.cache,
            fastmath=_FASTMATH,
        )
        return vectorize(self.func)


class ndreduce(NumbaBase):
    """Create an N-dimensional aggregation function.

    Functions should have signatures of the form output_type(input_type), where
    input_type and output_type are numba dtypes. This decorator rewrites them
    to accept input arrays of arbitrary dimensionality, with an additional
    optional `axis`, which accepts any spelling `normalize_axis` does (defaulting
    to `axis=None` for all axes).

    For example, to write a simplified version of `np.sum(arr, axis=None)`::

        from numba import float64

        @ndreduce([
            float64(float64)
        ])
        def sum(a):
            asum = 0.0
            for ai in a.flat:
                asum += ai
            return asum

    A call picks a signature by its array's dtype, the way numpy picks among a ufunc's
    loops: the signature for that dtype if there is one, otherwise the first listed
    signature the dtype can safely cast to, so with the list above an `int32` array is
    reduced as `float64`. A call compiles only the signature it picks, so adding a
    signature costs compile time only for the callers that pick it.

    This is an "old" decorator, which has the advantage of never copying the array, even
    when the data is not contiguous. But it adds lots more complication, and the current
    implementation restricts any additional scalar parameters, such as `ddof`. The "new"
    version of this is `ndaggregate`. More details at
    https://github.com/numbagg/numbagg/issues/218.
    """

    def __init__(self, func: Callable[..., Any], signature, **kwargs) -> None:
        self.func = func
        # NDReduce uses different types than the other funcs, and they seem difficult to
        # type, so ignoring for the moment.
        self.signature: Any = signature

        for sig in signature:
            if not hasattr(sig, "return_type"):
                raise ValueError(
                    f"signatures for ndreduce must be functions: {signature}"
                )
            if any(ndim(arg) != 0 for arg in sig.args):
                raise ValueError(
                    "all arguments in signature for ndreduce must be scalars: "
                    f" {signature}"
                )
            if ndim(sig.return_type) != 0:
                raise ValueError(
                    f"return type for ndreduce must be a scalar: {signature}"
                )

        super().__init__(func=func, **kwargs)

    @cached_property
    def transformed_func(self):
        return rewrite_ndreduce(self.func)

    @cache
    def gufunc(self, core_ndim, dtype: np.dtype, *, target: Targets):
        # "equiv" matches a signature's own dtype, byte-swapped or not.
        for casting in ("equiv", "safe"):
            for sig in self.signature:
                if np.can_cast(dtype, as_dtype(sig.args[0]), casting):
                    return self._compile(core_ndim, sig, target=target)
        raise TypeError(f"{self} does not support dtype {dtype}")

    @cache
    def _compile(self, core_ndim, sig, *, target: Targets):
        # Each signature takes 50-100ms to compile, once per number of reduced axes.
        numba_sig = (
            (sig.args[0][(slice(None),) * max(core_ndim, 1)],)
            + sig.args[1:]
            + (sig.return_type[:],)
        )
        gufunc_sig = gufunc_string_signature(
            numba_sig if core_ndim else (*sig.args, sig.return_type),
            returns_scalar=True,
        )

        # Can't use `cache=True` because of the dynamic ast transformation
        vectorize = numba.guvectorize(
            [numba_sig],
            gufunc_sig,
            nopython=True,
            target=target,
            fastmath=_FASTMATH,
        )
        return vectorize(self.transformed_func)

    def __call__(self, arr: NDArray[Any], *args, axis: AxisLike | None = None):
        # TODO: `nanmin` & `nanmax` raises a warning here for the default test
        # fixture; I can't figure out where it's coming from, and can't reproduce it
        # locally. So I'm ignoring so that we can still raise errors on other
        # warnings.
        func_name = getattr(self.func, "__name__", "")
        if func_name in ["nanmin", "nanmax"]:
            warn: Literal["ignore", "warn"] = "ignore"
        else:
            warn = "warn"

        with np.errstate(invalid=warn):
            if axis is None:
                core_ndim = arr.ndim
            else:
                axis = normalize_axis(axis)
                arr = np.moveaxis(arr, axis, range(-len(axis), 0, 1))
                core_ndim = len(axis)
            return self.gufunc(core_ndim, arr.dtype, target=self.target)(arr, *args)


class ndmoveexpmatrix(NumbaBase):
    """Create exponential moving window matrix functions.

    These functions take a 2D array and produce a 3D array of matrices
    for each time position using exponential decay (e.g., moving correlation/covariance matrices).

    Broadcasting and Dimension Conventions:
    - Core dimensions: `(m, n), (m), () -> (m, n, n)` where m=observations, n=variables.
      Note this is observations-first, the opposite of the variables-first order that
      the static `ndmatrix` functions take.
    - Conceptual: The observations dimension is preserved and becomes the time axis,
      with n×n variable matrices added at the end for each time point
    - Broadcasting: Works with arbitrary leading dimensions
    - Alpha parameter: Supports scalar or array broadcasting

    Examples:
    - 2D input `(100, 3)` -> output `(100, 3, 3)` - matrix at each time
    - 3D input `(batch=2, obs=100, vars=3)` -> output `(2, 100, 3, 3)`
    - 4D input `(2, 5, 100, 3)` -> output `(2, 5, 100, 3, 3)`

    Each time step contains a matrix computed using exponentially weighted observations
    up to that time, with more recent observations having higher weight.
    """

    def __init__(
        self,
        func: Callable,
        signature: tuple[list[tuple], str],
        **kwargs,
    ):
        self.signature = signature
        super().__init__(func, **kwargs)

    def __call__(
        self,
        a: np.ndarray,
        alpha: float | np.ndarray,
        min_weight: float = 0,
        **kwargs,
    ):
        a = np.asarray(a)

        if a.ndim < 2:
            func_name = getattr(self.func, "__name__", "<unknown>")
            raise ValueError(
                f"{func_name} requires at least a 2D array with shape (..., obs, vars)."
            )

        # Exponential moving matrix functions use fixed convention: (..., obs, vars) -> (..., obs, vars, vars)
        # No axis parameter - dimensions are fixed for consistency
        # obs_axis=-2 (preserved as time dimension), vars_axis=-1 (duplicated to matrix dims)

        # Handle alpha parameter - broadcast to observations dimension (second-to-last).
        # See the matching note in `ndmoveexp.__call__`: `alpha` and `min_weight` are
        # operands as far as loop selection is concerned, so a float64 one would
        # return float64 even for float32 input.
        dtype = np.result_type(a.dtype, np.float32)
        min_weight_arr = np.asarray(min_weight, dtype=dtype)
        # A 0-d array is a scalar, as it is to numpy.
        if not isinstance(alpha, np.ndarray) or alpha.ndim == 0:
            alpha = np.broadcast_to(np.asarray(alpha, dtype=dtype), a.shape[-2])
        else:
            alpha = alpha.astype(dtype, copy=False)

        gufunc = self.gufunc(target=self.target)
        with np.errstate(invalid="ignore", divide="ignore"):
            return gufunc(a, alpha, min_weight_arr, **kwargs)

    @cache
    def gufunc(self, *, target):
        vectorize = numba.guvectorize(
            *self.signature,
            nopython=True,
            target=target,
            cache=self.cache,
            fastmath=_FASTMATH,
        )
        return vectorize(self.func)


# Layer categories and which backends they allow
_LAYER_CATEGORIES = {
    "default": {"tbb", "omp", "workqueue"},
    "safe": {"tbb"},
    "threadsafe": {"tbb", "omp"},
    # OpenMP is not fork-safe on Linux, but is on other platforms
    "forksafe": {"tbb", "workqueue", "omp"}
    if sys.platform != "linux"
    else {"tbb", "workqueue"},
}


def _is_in_unsafe_thread_pool() -> bool:
    """
    Check if we're running in a ThreadPoolExecutor with a non-thread-safe
    numba backend.

    This is important because running parallel numba code with workqueue
    backend inside a ThreadPoolExecutor can cause deadlocks or other issues.
    """
    current_thread = threading.current_thread()
    # ThreadPoolExecutor threads typically have names like 'ThreadPoolExecutor-0_1'
    in_thread_pool = current_thread.name.startswith("ThreadPoolExecutor")

    if not in_thread_pool:
        return False

    # We're in a thread pool - check if the backend is safe for this
    return not _is_threading_layer_threadsafe()


@cache
def _thread_backend() -> str:
    """
    Get the numba threading backend that will be used, properly respecting
    user configuration in THREADING_LAYER and THREADING_LAYER_PRIORITY.

    Returns the backend name: "tbb", "omp", or "workqueue".
    """
    # numba.config attributes are not in type stubs
    layer_choice = cast(str, numba.config.THREADING_LAYER)  # ty:ignore[missing-attribute]

    # Direct backend name (not a category)
    if layer_choice not in _LAYER_CATEGORIES:
        return layer_choice if _is_backend_available(layer_choice) else "workqueue"

    # Category like "default", "safe", "threadsafe", "forksafe"
    allowed_backends = _LAYER_CATEGORIES[layer_choice]

    # numba.config attributes are not in type stubs
    for backend in cast(list[str], numba.config.THREADING_LAYER_PRIORITY):  # ty:ignore[missing-attribute]
        if backend in allowed_backends and _is_backend_available(backend):
            return backend

    # Shouldn't happen as workqueue is usually in allowed backends
    return "workqueue"


def _is_backend_available(backend: str) -> bool:
    """Check if a threading backend is available."""
    if backend == "workqueue":
        return True  # Always available (built-in)

    try:
        importlib.import_module(f"numba.np.ufunc.{backend}pool")
        return True
    except ImportError:
        return False


def _is_threading_layer_threadsafe() -> bool:
    """Check if the current numba threading layer is thread-safe."""
    layer = _thread_backend()
    return layer in _LAYER_CATEGORIES["threadsafe"]
