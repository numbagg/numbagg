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


_ALPHABET = "abcdefghijkmnopqrstuvwxyz"
_FASTMATH = _set_fast_math()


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


def _operand_type(operand: Any) -> np.dtype | type | None:
    """What numpy picks a gufunc loop by: an array's or numpy scalar's dtype, or the type
    of a Python scalar. `None` for anything else, such as a list or a pandas array."""
    # Every call runs this, so arrays, the common case, come first.
    if type(operand) is np.ndarray:
        return operand.dtype
    # numpy 1 also weighs a Python int's value, so one outside int32 is left to numpy.
    if type(operand) is int and not -(2**31) <= operand < 2**31:
        return None
    if type(operand) in (bool, int, float, complex):
        return type(operand)
    dtype = getattr(operand, "dtype", None)
    return dtype if isinstance(dtype, np.dtype) else None


def _as_array(operand: Any) -> Any:
    """`operand` as an array, for a data operand of a decorator's `__call__`.

    An object numpy dispatches ufuncs to, such as a pandas or xarray object, passes
    through unchanged, since the gufunc already handles it and returns its type. Any
    other array-like, such as a list, gets `np.asarray`, as numpy's own functions do.
    """
    # Every call runs this, so arrays, the common case, come first.
    if type(operand) is np.ndarray or hasattr(type(operand), "__array_ufunc__"):
        return operand
    return np.asarray(operand)


def _as_arrays(operands: tuple) -> tuple:
    """`_as_array` on each of `operands`, returning them as they are when all are
    arrays, the common case, since every call of a moving function runs this."""
    for operand in operands:
        if type(operand) is not np.ndarray:
            return tuple(map(_as_array, operands))
    return operands


def dtype_loops(
    loop: Callable[[Type, Type], Any],
    result: Callable[[np.dtype], np.dtype] = lambda dtype: dtype,
) -> list:
    """A function's loops, one per bool, integer and float dtype, from
    `loop(input, result)`, each with the dtype `result` gives its input.

    Each input dtype has its own loop, ahead of every dtype it can safely cast to, so
    numpy picks that loop rather than casting the input.
    """
    dtypes = map(
        np.dtype, ["?", "i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", "f4", "f8"]
    )
    return [loop(numba.from_dtype(d), numba.from_dtype(result(d))) for d in dtypes]


def float_result(*dtypes: np.dtype) -> np.dtype:
    """The result dtype of a float-valued function on arrays of `dtypes`: float64 for
    bool and integers, as from numpy's `mean`, and otherwise their float type, at
    least float32. The exponential decorators give it their arrays' dtypes, to choose
    the dtype of `alpha` and `min_weight`."""
    dtype = np.result_type(*dtypes)
    if dtype.kind in "biu":
        return np.dtype(np.float64)
    return np.result_type(dtype, np.float32)


# Cached, since the grouped functions ask for it on every call.
@cache
def sum_result(dtype: np.dtype) -> np.dtype:
    """The dtype of numpy's sum or product of `dtype`: int64 for bool and signed
    integers, and uint64 for unsigned ones, so that a sum of small integers doesn't
    overflow."""
    return np.sum(np.zeros(0, dtype)).dtype


def float_loops(loop: Callable[[Type, Type], Any]) -> list:
    """The `dtype_loops` of a float-valued function, with result dtypes from
    `float_result`.

    The function converts each value to float64 as it reads it, so integer input gets
    the result of its float64 cast, without that cast's copy. Adding a value to a
    float accumulator converts it; a function that multiplies values reads each as
    `out.dtype.type(a[i])`, since a product of two 64-bit integers can overflow.
    """
    return dtype_loops(loop, float_result)


T = TypeVar("T", bound="NumbaBase")


class NumbaBase:
    """Base for the decorators, which compile `func` into a gufunc.

    `signature` lists the loops the gufunc supports, each a tuple of numba types laid
    out by `layout`, such as `"(n),()->(n)"`. Each loop takes 50-100ms to compile, so a
    call compiles just the loop numpy would choose when that choice is certain: when
    its arrays have exactly the dtypes of the first loop they can safely cast to, as a
    float64 array does with a float64 loop, and it passes no output or keyword
    arguments of its own. Any other call compiles every loop and lets numpy choose, as
    numba's `guvectorize` does. Results are the same either way.
    """

    func: Callable[..., Any]
    signature: Any
    layout: str

    def __init__(
        self, func: Callable[..., Any], supports_parallel: bool = True
    ) -> None:
        self.func = func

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

    def _input_dtypes(self, loop) -> list[np.dtype]:
        return [as_dtype(getattr(t, "dtype", t)) for t in loop[:-1]]

    def _loops(self, operand_types: tuple, has_kwargs: bool) -> tuple:
        """The loops to compile for a call, given its operands' `_operand_type`s."""
        loops = tuple(self.signature)
        if (
            has_kwargs
            # An output passed positionally.
            or len(operand_types) != len(self._input_dtypes(loops[0]))
            # `in` would compare with `==`, and a float64 dtype equals `None`.
            or any(t is None for t in operand_types)
        ):
            return loops
        loop_dtypes = [self._input_dtypes(loop) for loop in loops]
        # An operand with the same dtype in every loop, such as `ddof` or `window`,
        # can't choose the loop: numpy casts it to that dtype whichever loop runs.
        fixed = [len(set(dtypes)) == 1 for dtypes in zip(*loop_dtypes)]
        for loop, dtypes in zip(loops, loop_dtypes, strict=True):
            # A Python scalar fits any numeric operand of a loop, so only the operands
            # with a dtype decide.
            pairs = [
                (t, d, f)
                for t, d, f in zip(operand_types, dtypes, fixed, strict=True)
                if isinstance(t, np.dtype)
            ]
            if all(np.can_cast(t, d, "safe") for t, d, _ in pairs):
                # "equiv" lets a byte-swapped array count as the loop's dtype.
                if all(f or np.can_cast(t, d, "equiv") for t, d, f in pairs):
                    return (loop,)
                return loops
        return loops

    def _compiled(self, operands: tuple, kwargs: dict) -> GUFunc:
        operand_types = tuple(map(_operand_type, operands))
        return self._gufunc_for(operand_types, bool(kwargs), self.target)

    @cache
    def _gufunc_for(
        self, operand_types: tuple, has_kwargs: bool, target: Targets
    ) -> GUFunc:
        # Every call looks this up, by operand types, which are quick to hash. Calls
        # that need the same loops share their compile through `gufunc`.
        return self.gufunc(self._loops(operand_types, has_kwargs), target=target)

    @cache
    def gufunc(self, loops: tuple, *, target: Targets) -> GUFunc:
        vectorize: Callable[..., GUFunc | Any] = numba.guvectorize(
            list(loops),
            self.layout,
            nopython=True,
            target=target,
            fastmath=_FASTMATH,
        )
        return vectorize(self.func)


class NumbaBaseSimple(NumbaBase, metaclass=abc.ABCMeta):
    """
    Decorators which don't do any rewriting and all operands share core dims (all except
    the reduction functions + quantiles)
    """

    signature: list[NumbaTypes]
    # Whether the output is a scalar per gufunc call, whatever the last loop operand's
    # dimensions, as for an aggregation's `out[0]`.
    returns_scalar: bool = False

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
        self.layout = gufunc_string_signature(
            signature[0], returns_scalar=self.returns_scalar
        )
        super().__init__(func=func, supports_parallel=supports_parallel)


class ndaggregate(NumbaBaseSimple):
    """
    The decorator for simple aggregations.

    This is the "new" form of `ndreduce`.
    """

    returns_scalar = True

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
        ddof: float = 1,
        axis: AxisLike | None = None,
    ):
        # numpy's `nansum` and the like accept any array-like, and so do these. An
        # ndarray subclass passes through, as it did when only arrays were accepted.
        arrays = tuple(
            a if isinstance(a, np.ndarray) else np.asarray(a) for a in arrays
        )

        if axis is None:
            axis = tuple(range(arrays[0].ndim))
        else:
            axis = normalize_axis(axis)

        # Optimize axis order based on memory layout for better performance
        axis = self._optimize_axis_order(arrays[0], axis)

        arrays = tuple(move_axes(a, axis) for a in arrays)

        operands = (*arrays, ddof) if self.supports_ddof else arrays
        return self._compiled(operands, {})(*operands, axis=-1)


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
        arr = _as_arrays(arr)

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
        operands = (*arr, window, min_count)
        gufunc = self._compiled(operands, kwargs)
        # TODO: moving window functions raise warnings here for the default test
        # fixtures; I can't figure out where it's coming from, and can't reproduce it
        # locally. So I'm ignoring so that we can still raise errors on other
        # warnings.
        with np.errstate(invalid="ignore"):
            return gufunc(*operands, axis=axis, **kwargs)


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
        arr = _as_arrays(arr)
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
        # non-exponential moving function. Materialize both in the dtype of the
        # result the input arrays select.
        # `np.asarray` rather than `float` on `min_weight` because it's the cast we
        # need and nothing more: `min_weight` has no core dimension, so an array of it
        # broadcasts over the leading dimensions, and `float` would newly reject that.
        dtype = float_result(*(a.dtype for a in arr))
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
            operands = (*arr, alpha, min_weight_arr)
            return self._compiled(operands, kwargs)(*operands, axes=axes, **kwargs)


class ndfill(NumbaBase):
    """Decorator for fill functions, which have a loop for every numeric dtype."""

    layout = "(n),()->(n)"

    def _loops(self, operand_types: tuple, has_kwargs: bool) -> tuple:
        dtype = operand_types[0]
        if not (isinstance(dtype, np.dtype) and np.issubdtype(dtype, np.number)):
            raise TypeError(f"Unsupported dtype for fill operation: {dtype}")
        numba_type = numba.from_dtype(dtype)
        limit_type = numba.int32 if dtype == np.int32 else numba.int64
        return ((numba_type[:], limit_type, numba_type[:]),)

    def __call__(
        self,
        arr: NumericArrayT,
        *,
        limit: None | int = None,
        axis: AxisLike = -1,
        **kwargs,
    ) -> NumericArrayT:
        """Call the dynamically compiled function."""
        arr = _as_array(arr)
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

        return self._compiled((arr, limit), kwargs)(arr, limit, axis=axis, **kwargs)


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
        keeps_bool: bool = False,
        result: Callable[[np.dtype], np.dtype] = lambda dtype: dtype,
    ) -> None:
        self.supports_bool: bool = supports_bool
        # Whether bool input gives a bool result, rather than being converted to
        # int32. The reduction runs on a zero-copy uint8 view, which numba reduces
        # faster than bool; uint8's lowest value, 0, is `False`.
        self.keeps_bool: bool = keeps_bool
        self.supports_ints: bool = supports_ints
        self.supports_ddof: bool = supports_ddof
        # The result's dtype, given the values' dtype.
        self.result = result
        self.func = func
        super().__init__(func=func)

    @cache
    def gufunc(self, core_ndim, values_dtype, labels_dtype, *, target: Targets):
        values_type = numba.from_dtype(values_dtype)
        labels_type = numba.from_dtype(labels_dtype)
        result_type = numba.from_dtype(self.result(values_dtype))

        slices = (slice(None),) * core_ndim
        if self.supports_ddof:
            numba_sig: list[NumbaTypes] = [
                (values_type[slices], labels_type[slices], numba.int64, result_type[:])
            ]
            gufunc_sig = f"{','.join(2 * [_gufunc_arg_str(numba_sig[0][0])])},(),(z)"
        else:
            numba_sig = [(values_type[slices], labels_type[slices], result_type[:])]
            gufunc_sig = f"{','.join(2 * [_gufunc_arg_str(numba_sig[0][0])])},(z)"

        vectorize: Callable[..., GUFunc | Any] = numba.guvectorize(
            numba_sig,
            gufunc_sig,
            nopython=True,
            target=target,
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

        bool_result = False
        if values.dtype == np.bool_:
            if not self.supports_bool:
                func_name = getattr(self.func, "__name__", "<unknown>")
                raise TypeError(
                    f"{func_name} does not support boolean input. "
                    "Convert to a numeric type first."
                )
            if self.keeps_bool:
                values = values.view(np.uint8)
                bool_result = True
            else:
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
        else:
            values_dtype = values.dtype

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
        result = np.empty(broadcast_shape + (num_labels,), self.result(values_dtype))
        args: tuple = (values, labels)

        if self.supports_ddof:
            args += (ddof,)
        args += (result,)

        gufunc(*args)
        return result.view(np.bool_) if bool_result else result


class NumbaBaseLayout(NumbaBase):
    """Decorators given their loops and the layout they share, as `(loops, layout)`,
    for when the layout can't be derived from the loops."""

    def __init__(
        self,
        func: Callable[..., Any],
        signature: tuple[list[tuple], str],
        **kwargs,
    ) -> None:
        self.signature, self.layout = signature
        super().__init__(func, **kwargs)


class ndmatrix(NumbaBaseLayout):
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

    def __call__(
        self,
        a: np.ndarray,
        **kwargs,
    ):
        if not isinstance(a, np.ndarray):
            a = np.asarray(a)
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

        gufunc = self._compiled((a,), kwargs)
        # axes specifies which axes contain the core dimensions
        # For our signature "(vars,obs)->(vars,vars)":
        # - Input has 2 core dims: second-to-last (vars) and last (obs)
        # - Output has 2 core dims: last two dimensions (vars,vars)
        result = gufunc(a, axes=[(-2, -1), (-2, -1)], **kwargs)

        return result


class ndmovematrix(NumbaBaseLayout):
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

        operands = (a, window, min_count)
        return self._compiled(operands, kwargs)(*operands, **kwargs)


_NUMPY_QUANTILE_EXACT_SCALAR_TYPE = np.lib.NumpyVersion(np.__version__) >= "2.4.0"


def _is_weak_quantile(quantiles) -> bool:
    """Whether numpy treats this quantile as a Python scalar for the result dtype.

    numpy 2.4's `quantile` and `nanquantile` test `type(q) in (int, float)`, so a
    `np.float64` quantile promotes float32 input to float64. Earlier versions test
    `isinstance(q, (int, float))`, under which `np.float64`, a `float` subclass,
    takes the input's dtype.
    """
    if _NUMPY_QUANTILE_EXACT_SCALAR_TYPE:
        return type(quantiles) in (int, float)
    return isinstance(quantiles, (int, float))


class ndquantile(NumbaBaseLayout):
    def __call__(
        self,
        a: np.ndarray,
        quantiles: float | Iterable[float],
        axis: AxisLike | None = None,
        **kwargs,
    ) -> Any:
        # For float input numpy keeps the input's dtype unless the quantiles are
        # floats wider than it: a Python-scalar quantile takes the input's dtype, so
        # the median of a float32 array is float32, an integer or bool quantile array
        # leaves the input's dtype alone, and float quantiles promote with it, so a
        # list of floats gives float64 and a float32 array keeps float32. Which
        # scalars count as Python scalars depends on the numpy version (see
        # `_is_weak_quantile`). This follows numpy for float32 and float16 input,
        # returning float32 where numpy keeps either, as the other float-valued
        # functions do, but keeps the quantile itself in float64.
        if not isinstance(a, np.ndarray):
            a = np.asarray(a)
        weak = _is_weak_quantile(quantiles)
        quantiles = np.asarray(quantiles)
        float32_result = (
            a.dtype.kind == "f"
            and a.dtype.itemsize <= 4
            and (
                weak
                or quantiles.dtype.kind in "biu"
                or (quantiles.dtype.kind == "f" and quantiles.dtype.itemsize <= 4)
            )
        )
        # The gufunc has one core dimension for quantiles. Flatten them so
        # extra dimensions don't broadcast against the input's non-reduced axes.
        if quantiles.ndim > 2:
            raise ValueError("quantiles must be a scalar, 1-d or 2-d array")
        quantile_shape = quantiles.shape
        if quantiles.ndim != 1:
            quantiles = quantiles.reshape(-1)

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

        # An integer or bool quantile array can only hold 0 and 1 here. For those numpy
        # doesn't interpolate: the rank `(n - 1) * q` is an integer index, so it takes
        # that element of the sorted slice, in the input's dtype (the "No interpolation
        # needed" branch of `_quantile` in `numpy/lib/_function_base_impl.py`). That's
        # the slice's non-NaN minimum or maximum, exact next to an infinity, where
        # interpolating gives `inf * 0`. An empty slice has no element to take, and
        # numpy returns float NaN for it as the interpolating path does; an empty
        # quantile array has nothing to stack, and the gufunc path handles it.
        if (
            quantiles.dtype.kind in "biu"
            and quantiles.size
            and a.shape[-1]
            and not kwargs
        ):
            return _unwrap_0d(self._take_extremes(a, quantiles, quantile_shape), kwargs)

        # - 1st array is our input; we've moved the axes to the final axis.
        # - 2nd is the quantiles array, and is always only a single axis.
        # - 3rd array is the result array, and returns a final axis for quantiles.
        axes: list[int] = [-1, -1, -1]

        # The loops' quantiles are float64 in both, so numpy can't choose between
        # them by operand dtype; compile just the one this call needs.
        quantiles = quantiles.astype(np.float64, copy=False)
        loop = self.signature[1] if float32_result else self.signature[0]
        gufunc = self.gufunc((loop,), target=self.target)
        # TODO: `nanquantile` raises a warning here for the default test
        # fixture; I can't figure out where it's coming from, and can't reproduce it
        # locally. So I'm ignoring so that we can still raise errors on other
        # warnings.
        func_name = getattr(self.func, "__name__", "")
        if func_name in ["nanquantile", "_nanmedian"]:
            warn: Literal["ignore", "warn"] = "ignore"
        else:
            warn = "warn"

        with np.errstate(invalid=warn):
            result = gufunc(a, quantiles, axes=axes, **kwargs)

        # numpy returns quantiles as the first axis, so we move ours to that position too
        result = np.moveaxis(result, -1, 0)
        if len(quantile_shape) != 1:
            result = result.reshape(quantile_shape + result.shape[1:])

        return _unwrap_0d(result, kwargs)

    @staticmethod
    def _take_extremes(
        a: np.ndarray, quantiles: np.ndarray, quantile_shape: tuple[int, ...]
    ) -> np.ndarray:
        # `a` has its reduced axes moved to one final axis, and `quantiles` is 1-d and
        # holds only 0 and 1. numbagg's `nanmin` and `nanmax` keep integer and bool
        # dtypes, give NaN for an all-NaN slice, and return float32 for float16 input
        # as the interpolating loop does.
        from numbagg.funcs import nanmax, nanmin

        extremes = {}
        for q in np.unique(quantiles):
            extremes[q] = (nanmax if q else nanmin)(a, axis=-1)
        result = np.stack([extremes[q] for q in quantiles])
        if len(quantile_shape) != 1:
            result = result.reshape(quantile_shape + result.shape[1:])
        return result


def _unwrap_0d(result: np.ndarray, kwargs: dict[str, Any]) -> Any:
    # A scalar quantile over every axis gives a 0-d result. `np.nanquantile` and
    # `np.nanmedian` return that as a numpy scalar, as numbagg's other aggregations
    # do. A result written to `out` stays an array, a view of `out`.
    if result.ndim == 0 and kwargs.get("out") is None:
        return result[()]
    return result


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

    Each signature is a loop, selected as `NumbaBase` describes, so with the list above
    an `int32` array is reduced as `float64`.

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

    def _input_dtypes(self, loop) -> list[np.dtype]:
        return [as_dtype(t) for t in loop.args]

    @cache
    def _gufunc_for(self, core_ndim: int, operand_types: tuple, target: Targets):
        return self.gufunc(core_ndim, self._loops(operand_types, False), target=target)

    @cache
    def gufunc(self, core_ndim, loops: tuple, *, target: Targets):
        # Compiled once per number of reduced axes.
        numba_sigs = [
            (sig.args[0][(slice(None),) * max(core_ndim, 1)],)
            + sig.args[1:]
            + (sig.return_type[:],)
            for sig in loops
        ]
        sig = loops[0]
        gufunc_sig = gufunc_string_signature(
            numba_sigs[0] if core_ndim else (*sig.args, sig.return_type),
            returns_scalar=True,
        )

        vectorize = numba.guvectorize(
            numba_sigs,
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

        arr = _as_array(arr)
        with np.errstate(invalid=warn):
            if axis is None:
                core_ndim = arr.ndim
            else:
                axis = normalize_axis(axis)
                arr = np.moveaxis(arr, axis, range(-len(axis), 0, 1))
                core_ndim = len(axis)
            operand_types = tuple(map(_operand_type, (arr, *args)))
            gufunc = self._gufunc_for(core_ndim, operand_types, self.target)
            return gufunc(arr, *args)


class ndmoveexpmatrix(NumbaBaseLayout):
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
        dtype = float_result(a.dtype)
        min_weight_arr = np.asarray(min_weight, dtype=dtype)
        # A 0-d array is a scalar, as it is to numpy.
        if not isinstance(alpha, np.ndarray) or alpha.ndim == 0:
            alpha = np.broadcast_to(np.asarray(alpha, dtype=dtype), a.shape[-2])
        else:
            alpha = alpha.astype(dtype, copy=False)

        operands = (a, alpha, min_weight_arr)
        with np.errstate(invalid="ignore", divide="ignore"):
            return self._compiled(operands, kwargs)(*operands, **kwargs)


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
