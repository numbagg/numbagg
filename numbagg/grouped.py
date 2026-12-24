import numba
import numpy as np
from numba.core import types
from numba.extending import overload
from numba.np.numpy_support import as_dtype

from .decorators import groupndreduce, sum_result
from .utils import FloatArray, GenericArray, IntArray


def _int64_result(dtype: np.dtype) -> np.dtype:
    """The result dtype of counts and positions, whatever the values' dtype."""
    return np.dtype(np.int64)


def _empty_group_value(out):
    """The value a group with no values gets in `out`: NaN for floats, and the
    dtype's lowest value, `np.iinfo(dtype).min`, for integers, which have no NaN.
    Bool input reaches here as uint8, whose lowest value, 0, is `False`."""
    raise NotImplementedError  # only callable from numba


@overload(_empty_group_value)
def _empty_group_value_impl(out):
    if isinstance(out.dtype, types.Integer):
        lowest = np.iinfo(as_dtype(out.dtype)).min
        return lambda out: lowest
    return lambda out: np.nan


@groupndreduce.wrap(supports_ints=False)
def group_nanmean(values: GenericArray, labels: IntArray, out: GenericArray) -> None:
    counts = np.zeros(out.shape, dtype=np.int64)
    out[:] = 0.0

    for indices in np.ndindex(values.shape):
        label = labels[indices]
        if label < 0:
            continue

        value = values[indices]
        if not np.isnan(value):
            counts[label] += 1
            out[label] += value

    for label in range(len(out)):
        count = counts[label]
        if count == 0:
            out[label] = np.nan
        else:
            out[label] /= count


@groupndreduce.wrap(result=sum_result)
def group_nansum(values: GenericArray, labels: IntArray, out: GenericArray) -> None:
    out[:] = 0
    for indices in np.ndindex(values.shape):
        label = labels[indices]
        if label < 0:
            continue

        value = values[indices]
        if not np.isnan(value):
            out[label] += value


@groupndreduce.wrap(result=_int64_result)
def group_nancount(values: GenericArray, labels: IntArray, out: GenericArray) -> None:
    out[:] = 0
    for indices in np.ndindex(values.shape):
        label = labels[indices]
        if label < 0:
            continue
        if not np.isnan(values[indices]):
            out[label] += 1


@groupndreduce.wrap(result=_int64_result)
def group_nanargmax(values: GenericArray, labels: IntArray, out: GenericArray) -> None:
    max_values = np.empty(out.shape, dtype=values.dtype)
    # -1 until the group has a value, and for a group that never does.
    out[:] = -1
    for flat_idx, indices in enumerate(np.ndindex(values.shape)):
        value = values[indices]
        label = labels[indices]
        if label >= 0 and not np.isnan(value):
            if out[label] == -1 or value > max_values[label]:
                max_values[label] = value
                out[label] = flat_idx


@groupndreduce.wrap(result=_int64_result)
def group_nanargmin(values: GenericArray, labels: IntArray, out: GenericArray) -> None:
    min_values = np.empty(out.shape, dtype=values.dtype)
    # -1 until the group has a value, and for a group that never does.
    out[:] = -1
    for flat_idx, indices in enumerate(np.ndindex(values.shape)):
        value = values[indices]
        label = labels[indices]
        if label >= 0 and not np.isnan(value):
            if out[label] == -1 or value < min_values[label]:
                min_values[label] = value
                out[label] = flat_idx


@groupndreduce.wrap(keeps_bool=True)
def group_nanfirst(values: GenericArray, labels: IntArray, out: GenericArray) -> None:
    """The first non-NaN value of each group.

    A group with no non-NaN values gets NaN for float input. Integer input keeps
    its dtype, which has no NaN, so such a group gets the dtype's lowest value,
    ``np.iinfo(dtype).min``: ``-32768`` for ``int16``, ``0`` for unsigned types.
    Boolean input keeps its dtype, as with ``np.min`` and ``np.max``, so such a
    group gets ``False``.
    """
    out[:] = _empty_group_value(out)
    # Tracked separately, as an integer group's first value can equal the fill.
    have_seen_value = np.zeros(out.shape, dtype=np.bool_)
    for indices in np.ndindex(values.shape):
        label = labels[indices]
        if label < 0:
            continue
        if not have_seen_value[label] and not np.isnan(values[indices]):
            have_seen_value[label] = True
            out[label] = values[indices]


@groupndreduce.wrap(keeps_bool=True)
def group_nanlast(values: GenericArray, labels: IntArray, out: GenericArray) -> None:
    """The last non-NaN value of each group.

    A group with no non-NaN values gets NaN for float input. Integer input keeps
    its dtype, which has no NaN, so such a group gets the dtype's lowest value,
    ``np.iinfo(dtype).min``: ``-32768`` for ``int16``, ``0`` for unsigned types.
    Boolean input keeps its dtype, as with ``np.min`` and ``np.max``, so such a
    group gets ``False``.
    """
    out[:] = _empty_group_value(out)
    for indices in np.ndindex(values.shape):
        label = labels[indices]
        if label < 0:
            continue
        if not np.isnan(values[indices]):
            out[label] = values[indices]


@groupndreduce.wrap(result=sum_result)
def group_nanprod(values: GenericArray, labels: IntArray, out: GenericArray) -> None:
    out[:] = 1
    for indices in np.ndindex(values.shape):
        label = labels[indices]
        if label < 0:
            continue
        if not np.isnan(values[indices]):
            out[label] *= values[indices]


@groupndreduce.wrap(result=sum_result)
def group_nansum_of_squares(
    values: GenericArray, labels: IntArray, out: GenericArray
) -> None:
    out[:] = 0
    for indices in np.ndindex(values.shape):
        label = labels[indices]
        if label < 0:
            continue
        if not np.isnan(values[indices]):
            out[label] += values[indices] ** 2


# Redo a group about its mean when its shifted sum of squares exceeds the centered
# value by more than this factor, i.e. when the subtraction cancelled ~10 bits.
_REDO_ABOVE = 1024.0


@numba.njit
def _sums_of_squared_deviations(values, labels, sums_of_squares, counts):
    """Each group's sum of squared deviations from its mean, and its count.

    One pass, shifted by each group's first value: `sum(d^2) - sum(d)^2 / n` with
    `d = x - first`, accumulated in float64. As the first value is one of the
    group's values, the subtraction cancels at most a factor of `n`; where it
    would cancel more than `_REDO_ABOVE`, a second pass about the mean redoes it
    exactly, so the result matches the two-pass `funcs.nanvar`.
    """
    shifts = np.zeros(sums_of_squares.shape, dtype=np.float64)
    sums = np.zeros(sums_of_squares.shape, dtype=np.float64)
    sums_of_squares[:] = 0.0
    counts[:] = 0
    for indices in np.ndindex(values.shape):
        label = labels[indices]
        if label < 0:
            continue
        value = values[indices]
        if not np.isnan(value):
            if counts[label] == 0:
                shifts[label] = value
            counts[label] += 1
            deviation = value - shifts[label]
            sums[label] += deviation
            sums_of_squares[label] += deviation * deviation

    redo = False
    for label in range(len(sums)):
        count = max(counts[label], 1)
        centered = sums_of_squares[label] - sums[label] * sums[label] / count
        if centered * _REDO_ABOVE < sums_of_squares[label]:
            redo = True
        sums_of_squares[label] = centered

    if redo:
        for label in range(len(sums)):
            shifts[label] += sums[label] / max(counts[label], 1)
            sums[label] = 0.0
            sums_of_squares[label] = 0.0
        for indices in np.ndindex(values.shape):
            label = labels[indices]
            if label < 0:
                continue
            value = values[indices]
            if not np.isnan(value):
                deviation = value - shifts[label]
                sums[label] += deviation
                sums_of_squares[label] += deviation * deviation
        for label in range(len(sums)):
            sums_of_squares[label] -= sums[label] * sums[label] / max(counts[label], 1)


@groupndreduce.wrap(supports_bool=False, supports_ints=False, supports_ddof=True)
def group_nanvar(
    values: FloatArray, labels: IntArray, ddof: int, out: FloatArray
) -> None:
    sums_of_squares = np.empty(out.shape, dtype=np.float64)
    counts = np.empty(out.shape, dtype=np.int64)
    _sums_of_squared_deviations(values, labels, sums_of_squares, counts)
    for label in range(len(out)):
        denom = counts[label] - ddof
        if denom <= 0:
            out[label] = np.nan
        else:
            out[label] = sums_of_squares[label] / denom


@groupndreduce.wrap(supports_bool=False, supports_ints=False, supports_ddof=True)
def group_nanstd(
    values: FloatArray, labels: IntArray, ddof: int, out: FloatArray
) -> None:
    sums_of_squares = np.empty(out.shape, dtype=np.float64)
    counts = np.empty(out.shape, dtype=np.int64)
    _sums_of_squared_deviations(values, labels, sums_of_squares, counts)
    for label in range(len(out)):
        denom = counts[label] - ddof
        if denom <= 0:
            out[label] = np.nan
        else:
            out[label] = np.sqrt(sums_of_squares[label] / denom)


@groupndreduce.wrap(keeps_bool=True)
def group_nanmin(values: GenericArray, labels: IntArray, out: GenericArray) -> None:
    """The minimum non-NaN value of each group.

    A group with no non-NaN values gets NaN for float input. Integer input keeps
    its dtype, which has no NaN, so such a group gets the dtype's lowest value,
    ``np.iinfo(dtype).min``: ``-32768`` for ``int16``, ``0`` for unsigned types.
    Boolean input keeps its dtype, as with ``np.min`` and ``np.max``, so such a
    group gets ``False``.
    """
    out[:] = _empty_group_value(out)
    have_seen_value = np.zeros(out.shape, dtype=np.bool_)

    for indices in np.ndindex(values.shape):
        label = labels[indices]
        if label < 0:
            continue
        value = values[indices]
        if not np.isnan(value) and (not have_seen_value[label] or value < out[label]):
            out[label] = value
            have_seen_value[label] = True


@groupndreduce.wrap(keeps_bool=True)
def group_nanmax(values: GenericArray, labels: IntArray, out: GenericArray) -> None:
    """The maximum non-NaN value of each group.

    A group with no non-NaN values gets NaN for float input. Integer input keeps
    its dtype, which has no NaN, so such a group gets the dtype's lowest value,
    ``np.iinfo(dtype).min``: ``-32768`` for ``int16``, ``0`` for unsigned types.
    Boolean input keeps its dtype, as with ``np.min`` and ``np.max``, so such a
    group gets ``False``.
    """
    out[:] = _empty_group_value(out)
    have_seen_value = np.zeros(out.shape, dtype=np.bool_)

    for indices in np.ndindex(values.shape):
        label = labels[indices]
        if label < 0:
            continue
        value = values[indices]
        if not np.isnan(value) and (not have_seen_value[label] or value > out[label]):
            out[label] = value
            have_seen_value[label] = True


@groupndreduce.wrap()
def group_nanany(values: GenericArray, labels: IntArray, out: GenericArray) -> None:
    out[:] = 0  # assuming 0 is 'False' for the given dtype

    for indices in np.ndindex(values.shape):
        label = labels[indices]
        if label < 0:
            continue
        value = values[indices]
        if not np.isnan(value) and value:
            out[label] = 1


@groupndreduce.wrap()
def group_nanall(values: GenericArray, labels: IntArray, out: GenericArray) -> None:
    out[:] = 1  # assuming 1 is 'True' for the given dtype

    for indices in np.ndindex(values.shape):
        label = labels[indices]
        if label < 0:
            continue
        value = values[indices]
        if not np.isnan(value) and not value:
            out[label] = 0
