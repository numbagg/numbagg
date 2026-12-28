import numpy as np
from numba import int64, njit

from .decorators import float_loops, ndmove
from .utils import FloatArrayT


@ndmove.wrap(float_loops(lambda T, R: (T[:], int64, int64, R[:])))
def move_mean(a: FloatArrayT, window: int, min_count: int, out: FloatArrayT) -> None:
    asum = 0.0
    count = 0
    min_count = max(min_count, 1)

    # We previously had an initial loop which filled NaNs before `min_count`, but it
    # didn't have a discernible effect on performance.

    for i in range(window):
        ai = a[i]
        if not np.isnan(ai):
            asum += ai
            count += 1
        out[i] = asum / count if count >= min_count else np.nan

    for i in range(window, len(a)):
        ai = a[i]
        aold = a[i - window]

        ai_valid: bool = not np.isnan(ai)
        aold_valid: bool = not np.isnan(aold)

        # We previously had a single operation where both variables are valid, but it
        # caused some numerical instability for float32 values. For example the
        # `test_numerical_issues_float32_move_mean_1` test fails. While it had a 10%
        # performance impact relative to the previous if / elif, the current mode with
        # just two `if` branches is about 10% faster than the previous mode; maybe it
        # can execute both branches in parallel?

        # if ai_valid and aold_valid:
        #     asum += ai - aold
        # elif ...

        if aold_valid:
            asum -= aold
            count -= 1
        if ai_valid:
            asum += ai
            count += 1

        out[i] = asum / count if count >= min_count else np.nan


@ndmove.wrap(float_loops(lambda T, R: (T[:], int64, int64, R[:])))
def move_sum(a: FloatArrayT, window: int, min_count: int, out: FloatArrayT) -> None:
    asum = 0.0
    count = 0

    # We don't generally split these up into two loops, but in `move_sum` & `move_mean`,
    # they're sufficiently different that it's worthwhile.

    for i in range(window):
        ai = a[i]
        if not np.isnan(ai):
            asum += ai
            count += 1
        out[i] = asum if count >= min_count else np.nan

    for i in range(window, len(a)):
        ai = a[i]
        aold = a[i - window]

        ai_valid: bool = not np.isnan(ai)
        aold_valid: bool = not np.isnan(aold)

        # Similar to the comment in `move_mean`, we previously had a single operation if
        # both were valid. That causes numerical instability for float32 values with a
        # window of 1.
        #
        # But possibly — particularly with a sum — the old and new values are likely to
        # be closer to each other than to the accumulator, so the numerical instability
        # is worse with this approach. When testing — for example with
        # `test_numerical_issues_float32_move_sum_100`, both approaches seem to fail
        # when increasing the multiplier at approximately the same rate.

        if ai_valid:
            asum += ai
            count += 1
        if aold_valid:
            asum -= aold
            count -= 1

        out[i] = asum if count >= min_count else np.nan


# TODO: pandas doesn't use a `min_count`, which maybe makes sense, but also makes it inconsistent?
# @ndmove.wrap(
#     float_loops(lambda T, R: (T[:], int64, int64, R[:]))
# )
# def move_count(a, window, min_count, out):

#     count = 0

#     for i in range(window):
#         if not np.isnan(a[i]):
#             count += 1
#         out[i] = count if count >= min_count else np.nan

#     for i in range(window, len(a)):
#         if not np.isnan(a[i]):
#             count += 1
#         if not np.isnan(a[i - window]):
#             count -= 1
#         out[i] = count if count >= min_count else np.nan


# The variance kernels keep running sums of each value's deviation from a shift, and of
# the squared deviations, and compute the sum of squared deviations from the mean as
# `sum_sq - sum**2 / count`. Rounding leaves that difference with an absolute error of
# about `eps` times the largest `sum_sq` it has held. That error dominates once the
# difference falls far below that peak: on values far from the shift, or after an
# outlier or a level change leaves the window. Without a check, the error would persist
# for the rest of the series.
#
# So when the difference falls below `_RESHIFT_RATIO` of the peak, or isn't a
# non-negative number, the kernel moves the shift to the mean of the values in the
# window and recomputes the sums from those values. That bounds the relative error near
# `eps / _RESHIFT_RATIO` and uses only values inside the window. Data whose mean is far
# from zero triggers it once, on the first values; after that it takes the standard
# deviation falling a thousandfold, or the mean moving by about a thousand standard
# deviations, to trigger it again.
#
# Testing for that on every step costs more than the shift does, so each kernel has two
# loops. The fast one handles a full window with one value replacing another. It keeps
# only the extremes the test needs, and tests them once per block of `_BLOCK` steps. If
# the block fails, or a NaN enters or leaves, the `_careful` loop takes over from the
# last sums known to be good until the block's end.
_RESHIFT_RATIO = 1e-6
_BLOCK = 32
# Values beyond this, such as an infinity, can overflow the product of two sums of
# squares. No shift helps until such a value leaves the window, so the careful loops
# wait for that rather than recomputing the sums on every step.
_OVERFLOWING = 1e70


@njit
def _shifted_sums(a, start, stop, count):
    """The mean of the `count` non-NaN values in `a[start:stop]`, as a shift, and the
    sums of those values' deviations from it and of their squares."""
    total = 0.0
    for k in range(start, stop):
        ak = np.float64(a[k])
        if not np.isnan(ak):
            total += ak
    shift = total / count
    # `total / count` rounds away from a mean that isn't exact in binary, which would
    # leave a window of identical values with `sq_dev == 0` below a positive `peak`,
    # so it would reshift on every step. Correcting the shift by its mean residual
    # makes it exact for such a window.
    residual = 0.0
    for k in range(start, stop):
        ak = np.float64(a[k])
        if not np.isnan(ak):
            residual += ak - shift
    shift += residual / count
    dev_sum = sq_sum = 0.0
    for k in range(start, stop):
        ak = np.float64(a[k])
        if not np.isnan(ak):
            dev = ak - shift
            dev_sum += dev
            sq_sum += dev * dev
    return shift, dev_sum, sq_sum


@njit
def _move_var_careful(a, window, min_count, out, take_sqrt, start, stop, state):
    """Steps `start` to `stop` of `move_var`, reshifting wherever the sums need it."""
    shift, dev_sum, sq_sum, peak, count = state
    aold = 0.0
    for i in range(start, stop):
        if i >= window:
            aold = np.float64(a[i - window])
            if not np.isnan(aold):
                dev = aold - shift
                dev_sum -= dev
                sq_sum -= dev * dev
                count -= 1

        ai = np.float64(a[i])
        if not np.isnan(ai):
            dev = ai - shift
            dev_sum += dev
            sq_sum += dev * dev
            count += 1

        if sq_sum > peak:
            peak = sq_sum
        if count < min_count:
            out[i] = np.nan
            continue
        sq_dev = sq_sum - dev_sum * dev_sum / count
        if not (sq_dev >= peak * _RESHIFT_RATIO) and (
            np.isfinite(peak) or abs(aold) > _OVERFLOWING
        ):
            shift, dev_sum, sq_sum = _shifted_sums(
                a, max(i - window + 1, 0), i + 1, count
            )
            peak = sq_sum
            sq_dev = sq_sum - dev_sum * dev_sum / count
        variance = sq_dev / (count - 1)
        out[i] = np.sqrt(variance) if take_sqrt else variance
    return shift, dev_sum, sq_sum, peak, count


@njit
def _move_var_impl(a, window, min_count, out, take_sqrt):
    min_count = max(min_count, 2)
    i = min(window, len(a))
    state = _move_var_careful(
        a, window, min_count, out, take_sqrt, 0, i, (0.0, 0.0, 0.0, 0.0, 0)
    )
    while i < len(a):
        start = i
        stop = min(start + _BLOCK, len(a))
        shift, dev_sum, sq_sum, peak, count = state
        if count >= min_count:
            per_count = 1.0 / count
            per_dof = 1.0 / (count - 1)
            lowest = np.inf
            while i < stop:
                ai = np.float64(a[i])
                aold = np.float64(a[i - window])
                change = ai - aold
                if np.isnan(change):
                    break
                dev_sum += change
                # The difference of the two values' squared deviations.
                sq_sum += change * ((ai - shift) + (aold - shift))
                sq_dev = sq_sum - dev_sum * dev_sum * per_count
                peak = max(peak, sq_sum)
                lowest = min(lowest, sq_dev)
                variance = sq_dev * per_dof
                # Only a block that is about to be redone has a negative variance.
                out[i] = np.sqrt(abs(variance)) if take_sqrt else variance
                i += 1
            if lowest >= peak * _RESHIFT_RATIO and np.isfinite(sq_sum):
                state = shift, dev_sum, sq_sum, peak, count
            else:
                i = start
        if i < stop:
            state = _move_var_careful(
                a, window, min_count, out, take_sqrt, i, stop, state
            )
            i = stop


@ndmove.wrap(float_loops(lambda T, R: (T[:], int64, int64, R[:])))
def move_std(a: FloatArrayT, window: int, min_count: int, out: FloatArrayT) -> None:
    _move_var_impl(a, window, min_count, out, True)


@ndmove.wrap(float_loops(lambda T, R: (T[:], int64, int64, R[:])))
def move_var(a: FloatArrayT, window: int, min_count: int, out: FloatArrayT) -> None:
    _move_var_impl(a, window, min_count, out, False)


# Unlike `move_var` and `move_corr`, this keeps sums of the raw values. Checking a
# covariance for lost precision takes both variables' squared deviations, which it
# otherwise has no use for.
@ndmove.wrap(float_loops(lambda T, R: (T[:], T[:], int64, int64, R[:])))
def move_cov(
    a: FloatArrayT, b: FloatArrayT, window: int, min_count: int, out: FloatArrayT
) -> None:
    asum = 0.0
    bsum = 0.0
    prodsum = (
        0.0  # This will store the sum of products of corresponding values in a and b
    )
    count = 0
    min_count = max(min_count, 2)

    for i in range(len(a)):
        ai = out.dtype.type(a[i])
        bi = out.dtype.type(b[i])

        if i >= window:
            aold = out.dtype.type(a[i - window])
            bold = out.dtype.type(b[i - window])
            if not (np.isnan(aold) or np.isnan(bold)):
                asum -= aold
                bsum -= bold
                prodsum -= aold * bold
                count -= 1

        if not (np.isnan(ai) or np.isnan(bi)):
            asum += ai
            bsum += bi
            prodsum += ai * bi
            count += 1
        if count >= min_count:
            out[i] = (prodsum - asum * bsum / count) / (count - 1)
        else:
            out[i] = np.nan


@njit
def _shifted_co_sums(a, b, start, stop, count):
    """`_shifted_sums` for both variables over the `count` pairs in `a[start:stop]`,
    `b[start:stop]` where neither is NaN, with the sum of the products of their
    deviations."""
    total_a = total_b = 0.0
    for k in range(start, stop):
        ak = np.float64(a[k])
        bk = np.float64(b[k])
        if not (np.isnan(ak) or np.isnan(bk)):
            total_a += ak
            total_b += bk
    shift_a = total_a / count
    shift_b = total_b / count
    # As in `_shifted_sums`, correct each shift by its mean residual.
    residual_a = residual_b = 0.0
    for k in range(start, stop):
        ak = np.float64(a[k])
        bk = np.float64(b[k])
        if not (np.isnan(ak) or np.isnan(bk)):
            residual_a += ak - shift_a
            residual_b += bk - shift_b
    shift_a += residual_a / count
    shift_b += residual_b / count
    dev_sum_a = dev_sum_b = sq_sum_a = sq_sum_b = prod_sum = 0.0
    for k in range(start, stop):
        ak = np.float64(a[k])
        bk = np.float64(b[k])
        if not (np.isnan(ak) or np.isnan(bk)):
            dev_a = ak - shift_a
            dev_b = bk - shift_b
            dev_sum_a += dev_a
            dev_sum_b += dev_b
            sq_sum_a += dev_a * dev_a
            sq_sum_b += dev_b * dev_b
            prod_sum += dev_a * dev_b
    return shift_a, shift_b, dev_sum_a, dev_sum_b, sq_sum_a, sq_sum_b, prod_sum


# The co-deviation's rounding error is bounded by both variables' squared deviations.
# As neither of those exceeds its peak, testing the product of the two against the
# product of the peaks covers each of them.
@njit
def _move_corr_careful(a, b, window, min_count, out, start, stop, state):
    """Steps `start` to `stop` of `move_corr`, reshifting wherever the sums need it."""
    (
        shift_a,
        shift_b,
        dev_sum_a,
        dev_sum_b,
        sq_sum_a,
        sq_sum_b,
        prod_sum,
        peak_a,
        peak_b,
        count,
    ) = state
    aold = bold = 0.0
    for i in range(start, stop):
        if i >= window:
            aold = np.float64(a[i - window])
            bold = np.float64(b[i - window])
            if not (np.isnan(aold) or np.isnan(bold)):
                dev_a = aold - shift_a
                dev_b = bold - shift_b
                dev_sum_a -= dev_a
                dev_sum_b -= dev_b
                sq_sum_a -= dev_a * dev_a
                sq_sum_b -= dev_b * dev_b
                prod_sum -= dev_a * dev_b
                count -= 1

        ai = np.float64(a[i])
        bi = np.float64(b[i])
        if not (np.isnan(ai) or np.isnan(bi)):
            dev_a = ai - shift_a
            dev_b = bi - shift_b
            dev_sum_a += dev_a
            dev_sum_b += dev_b
            sq_sum_a += dev_a * dev_a
            sq_sum_b += dev_b * dev_b
            prod_sum += dev_a * dev_b
            count += 1

        if sq_sum_a > peak_a:
            peak_a = sq_sum_a
        if sq_sum_b > peak_b:
            peak_b = sq_sum_b
        if count < min_count:
            out[i] = np.nan
            continue
        count_reciprocal = 1.0 / count
        sq_dev_a = sq_sum_a - dev_sum_a * dev_sum_a * count_reciprocal
        sq_dev_b = sq_sum_b - dev_sum_b * dev_sum_b * count_reciprocal
        if not (sq_dev_a * sq_dev_b >= peak_a * peak_b * _RESHIFT_RATIO) and (
            np.isfinite(peak_a * peak_b)
            or abs(aold) > _OVERFLOWING
            or abs(bold) > _OVERFLOWING
        ):
            shift_a, shift_b, dev_sum_a, dev_sum_b, sq_sum_a, sq_sum_b, prod_sum = (
                _shifted_co_sums(a, b, max(i - window + 1, 0), i + 1, count)
            )
            peak_a = sq_sum_a
            peak_b = sq_sum_b
            sq_dev_a = sq_sum_a - dev_sum_a * dev_sum_a * count_reciprocal
            sq_dev_b = sq_sum_b - dev_sum_b * dev_sum_b * count_reciprocal
        co_dev = prod_sum - dev_sum_a * dev_sum_b * count_reciprocal
        sq_devs = sq_dev_a * sq_dev_b
        # An overflow to infinity would otherwise give a correlation of zero.
        out[i] = co_dev / np.sqrt(sq_devs) if 0 < sq_devs < np.inf else np.nan
    return (
        shift_a,
        shift_b,
        dev_sum_a,
        dev_sum_b,
        sq_sum_a,
        sq_sum_b,
        prod_sum,
        peak_a,
        peak_b,
        count,
    )


@ndmove.wrap(float_loops(lambda T, R: (T[:], T[:], int64, int64, R[:])))
def move_corr(
    a: FloatArrayT, b: FloatArrayT, window: int, min_count: int, out: FloatArrayT
) -> None:
    min_count = max(min_count, 2)
    i = min(window, len(a))
    state = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0)
    state = _move_corr_careful(a, b, window, min_count, out, 0, i, state)
    while i < len(a):
        start = i
        stop = min(start + _BLOCK, len(a))
        (
            shift_a,
            shift_b,
            dev_sum_a,
            dev_sum_b,
            sq_sum_a,
            sq_sum_b,
            prod_sum,
            peak_a,
            peak_b,
            count,
        ) = state
        if count >= min_count:
            per_count = 1.0 / count
            lowest = np.inf
            while i < stop:
                ai = np.float64(a[i])
                bi = np.float64(b[i])
                aold = np.float64(a[i - window])
                bold = np.float64(b[i - window])
                change_a = ai - aold
                change_b = bi - bold
                if np.isnan(change_a + change_b):
                    break
                dev_a = ai - shift_a
                dev_b = bi - shift_b
                old_a = aold - shift_a
                old_b = bold - shift_b
                dev_sum_a += change_a
                dev_sum_b += change_b
                sq_sum_a += change_a * (dev_a + old_a)
                sq_sum_b += change_b * (dev_b + old_b)
                prod_sum += dev_a * dev_b - old_a * old_b
                mean_a = dev_sum_a * per_count
                sq_dev_a = sq_sum_a - dev_sum_a * mean_a
                sq_dev_b = sq_sum_b - dev_sum_b * dev_sum_b * per_count
                sq_devs = sq_dev_a * sq_dev_b
                peak_a = max(peak_a, sq_sum_a)
                peak_b = max(peak_b, sq_sum_b)
                lowest = min(lowest, sq_devs)
                co_dev = prod_sum - dev_sum_b * mean_a
                out[i] = co_dev / np.sqrt(sq_devs) if sq_devs > 0 else np.nan
                i += 1
            if lowest >= peak_a * peak_b * _RESHIFT_RATIO and np.isfinite(
                sq_sum_a + sq_sum_b
            ):
                state = (
                    shift_a,
                    shift_b,
                    dev_sum_a,
                    dev_sum_b,
                    sq_sum_a,
                    sq_sum_b,
                    prod_sum,
                    peak_a,
                    peak_b,
                    count,
                )
            else:
                i = start
        if i < stop:
            state = _move_corr_careful(a, b, window, min_count, out, i, stop, state)
            i = stop


# Re-export matrix functions for backward compatibility
from .moving_matrix import move_corrmatrix, move_covmatrix

__all__ = [
    "move_mean",
    "move_sum",
    "move_std",
    "move_var",
    "move_cov",
    "move_corr",
    "move_corrmatrix",
    "move_covmatrix",
]
