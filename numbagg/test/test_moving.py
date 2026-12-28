import warnings
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import numbagg as nb
from numbagg import (
    MOVE_FUNCS,
    MOVE_MATRIX_FUNCS,
    move_corr,
    move_corrmatrix,
    move_covmatrix,
    move_mean,
    move_sum,
)

from .conftest import COMPARISONS
from .util import array_order, arrays


@pytest.fixture(scope="function")
def rs():
    return np.random.RandomState(0)


@pytest.mark.parametrize("func", MOVE_FUNCS, ids=lambda f: f.__name__)
def test_move_funcs_preserve_shape(func, rs):
    """Every `MOVE_FUNCS` entry returns an array shaped like its input.

    That's what the tests parametrized over the list assume: `test_move_pandas_comp`
    below compares elementwise against pandas, and `test_property.py`'s
    `test_moving_bigger_arrays_have_same_beginning` slices the result along the
    moving axis. The matrix functions break it, appending a `vars x vars` dimension,
    which is why they sit in `MOVE_MATRIX_FUNCS` instead. Pinned here so a matrix
    function added to the wrong list fails once, rather than each consumer having to
    filter it back out.
    """
    array = rs.rand(3, 20)

    result = COMPARISONS[func]["numbagg"](array, window=5)()

    assert result.shape == array.shape


@pytest.mark.parametrize("func", MOVE_FUNCS)
@pytest.mark.parametrize("shape", [(3, 500)], indirect=True)
@pytest.mark.parametrize("window", [10, 50])
@pytest.mark.parametrize("min_count", [None, 0, 1, 3, "window"])
def test_move_pandas_comp(array, func, window, min_count):
    c = COMPARISONS[func]

    if min_count == "window":
        min_count = window

    result = c["numbagg"](array, window=window, min_count=min_count)()
    expected_pandas = c["pandas"](array, window=window, min_count=min_count)()

    assert_allclose(result, expected_pandas)

    if c.get("bottleneck"):
        if min_count == 0:
            pytest.skip("bottleneck doesn't support min_count=0")
        expected_bottleneck = c["bottleneck"](
            array, window=window, min_count=min_count
        )()
        assert_allclose(result, expected_bottleneck)


@pytest.mark.parametrize("func", MOVE_MATRIX_FUNCS, indirect=True)
@pytest.mark.parametrize(
    "shape", [(5, 100)], indirect=True
)  # (vars, obs) benchmark convention
@pytest.mark.parametrize("window", [10, 30])
@pytest.mark.parametrize("min_count", [None, "window"])
def test_move_matrix_pandas_comp(array, func, window, min_count):
    """Test matrix functions against pandas with various parameters."""
    c = COMPARISONS[func]

    if min_count == "window":
        min_count = window

    # Get numbagg result
    result = c["numbagg"](array, window=window, min_count=min_count)()

    # Get pandas result - need to handle the different output format
    pandas_callable = c["pandas"](array, window=window, min_count=min_count)
    pandas_result = pandas_callable()

    # Convert pandas MultiIndex DataFrame to 3D array for comparison.
    # Result shape is (..., obs, vars, vars), so we can infer dimensions from result.
    # Every observation appears in level 0 of the MultiIndex, and pandas' own
    # `min_periods` already puts NaN where the window is too short — so take
    # pandas at its word rather than re-deriving the NaN mask here, which would
    # only assert the mask against itself.
    n_obs = result.shape[-3]  # obs dimension
    n_vars = result.shape[-2]  # vars dimension (should equal result.shape[-1])
    expected_pandas = np.empty((n_obs, n_vars, n_vars))
    for t in range(n_obs):
        expected_pandas[t] = pandas_result.loc[t].values

    assert_allclose(result, expected_pandas)


@pytest.mark.parametrize("func_name", ["move_corrmatrix", "move_covmatrix"])
@pytest.mark.parametrize("window", [5])
@pytest.mark.parametrize("min_count", [1, 2, 3, 4, 5])
def test_move_matrix_pandas_min_count_simple(func_name, window, min_count):
    """Test matrix functions against pandas with different min_count values."""
    # Create test array directly in benchmark format (vars, obs)
    rs = np.random.RandomState(0)
    array = rs.rand(4, 15)  # (vars=4, obs=15)

    # Get the function
    func = move_corrmatrix if func_name == "move_corrmatrix" else move_covmatrix

    # Get comparisons
    c = COMPARISONS[func]

    # Get numbagg result
    result = c["numbagg"](array, window=window, min_count=min_count)()

    # Get pandas result and convert to our format
    pandas_callable = c["pandas"](array, window=window, min_count=min_count)
    pandas_result = pandas_callable()

    # Convert pandas MultiIndex DataFrame to 3D array
    # Result shape is (..., obs, vars, vars), so we can infer dimensions from result
    n_obs = result.shape[-3]  # obs dimension
    n_vars = result.shape[-2]  # vars dimension (should equal result.shape[-1])
    expected_pandas = np.empty((n_obs, n_vars, n_vars))
    for t in range(n_obs):
        expected_pandas[t] = pandas_result.loc[t].values

    assert_allclose(result, expected_pandas)


@pytest.mark.parametrize("shape", [(5, 20)], indirect=True)
@pytest.mark.parametrize("window", [5, 10])
@pytest.mark.parametrize("min_count", [1, 3, 5, 10])
def test_move_matrix_min_count(array, window, min_count):
    """Test that matrix functions handle min_count correctly."""
    # Transpose array for new (obs, vars) convention
    array_T = array.T

    if min_count > window:
        # Unsatisfiable, and rejected as such — see
        # `test_move_min_count_greater_than_window`. Kept in the parametrization so
        # the (window=5, min_count=10) pair still reaches this function.
        for func in (move_corrmatrix, move_covmatrix):
            with pytest.raises(ValueError, match="cannot be greater than window"):
                func(array_T, window=window, min_count=min_count)
        return

    # Test correlation matrix
    result_corr = move_corrmatrix(array_T, window=window, min_count=min_count)

    # Test covariance matrix
    result_cov = move_covmatrix(array_T, window=window, min_count=min_count)

    # Check that results are NaN where we don't have enough observations
    n_obs = array_T.shape[0]  # obs dimension in (obs, vars) format

    for t in range(n_obs):
        window_size = min(t + 1, window)

        if window_size < min_count:
            # Should be all NaN when we don't have enough observations
            assert np.all(np.isnan(result_corr[t])), (
                f"Expected NaN at position {t} for correlation"
            )
            assert np.all(np.isnan(result_cov[t])), (
                f"Expected NaN at position {t} for covariance"
            )
        else:
            # Check correlation matrix properties when we have enough data
            # Diagonal should be 1 for correlation (where not NaN)
            diag_corr = np.diag(result_corr[t])
            valid_diag = ~np.isnan(diag_corr)
            if np.any(valid_diag):
                assert_allclose(diag_corr[valid_diag], 1.0, rtol=1e-7)


@pytest.mark.parametrize("shape", [(3, 500)], indirect=True)
def test_move_mean_window(array):
    with pytest.raises(TypeError):
        move_mean(array, window=0.5)  # type: ignore
    with pytest.raises(ValueError):
        move_mean(array, window=-1)
    with pytest.raises(ValueError):
        move_mean(array, window=array.shape[-1] + 1)
    with pytest.raises(ValueError):
        move_mean(array, window=1, min_count=-1)


@pytest.mark.parametrize(
    "call",
    [
        lambda a: move_mean(a[0], window=5, min_count=6),
        lambda a: move_corr(a[0], a[0], window=5, min_count=6),
        lambda a: move_corrmatrix(a.T, window=5, min_count=6),
        lambda a: move_covmatrix(a.T, window=5, min_count=6),
    ],
    ids=["move_mean", "move_corr", "move_corrmatrix", "move_covmatrix"],
)
@pytest.mark.parametrize("shape", [(3, 20)], indirect=True)
def test_move_min_count_greater_than_window(array, call):
    # A `min_count` above `window` can never be satisfied, so every output value is
    # NaN — silently, before this was rejected. pandas (`min_periods 10 must be <=
    # window 5`) and bottleneck (`min_count (10) cannot be greater than window (5)`)
    # both raise, as does `move_func`, this file's own reference implementation, so
    # the all-NaN array was the odd one out and read as a real result.
    with pytest.raises(ValueError, match="cannot be greater than window"):
        call(array)


def test_move_axis_tuple():
    # A length-1 tuple axis is unpacked to the equivalent integer axis, which is what
    # xarray passes. The `.pyi` stubs have to allow it too, so this also pins the
    # declared `axis` type — `ty` rejects the call if the stub narrows back to `int`.
    array = np.arange(12.0).reshape(3, 4)
    expected = move_mean(array, window=2, axis=1)

    result = move_mean(array, window=2, axis=(1,))
    assert_allclose(result, expected)

    # Same for the two-array functions, whose axis is unpacked on the same path.
    assert_allclose(
        move_corr(array, array, window=2, axis=(1,)),
        move_corr(array, array, window=2, axis=1),
    )

    with pytest.raises(ValueError, match="only one axis can be passed"):
        move_mean(array, window=2, axis=(0, 1))


@pytest.mark.parametrize(
    "axis",
    [np.int64(1), np.array(1), [1], range(1, 2), np.array([1])],
    ids=["np-integer", "0d-array", "list", "range", "1d-array"],
)
def test_move_axis_spellings(axis):
    # numpy takes `SupportsIndex | Sequence[SupportsIndex]` for `axis`, and the
    # aggregations accept every one of those spellings. The moving functions used to
    # unpack tuples only, so a list — which is what dask passes — raised
    # `TypeError: tuple indices must be integers or slices, not list` from indexing
    # `arr.shape`.
    array = np.arange(12.0).reshape(3, 4)

    assert_allclose(
        move_mean(array, window=2, axis=axis), move_mean(array, window=2, axis=1)
    )
    assert_allclose(
        move_corr(array, array, window=2, axis=axis),
        move_corr(array, array, window=2, axis=1),
    )


def test_move_axis_multiple_axes_in_any_sequence():
    # The one-axis limit applies to every sequence spelling, not just tuples.
    array = np.arange(12.0).reshape(3, 4)

    for axis in [(0, 1), [0, 1], range(2), np.array([0, 1])]:
        with pytest.raises(ValueError, match="only one axis can be passed"):
            move_mean(array, window=2, axis=axis)


@pytest.mark.parametrize("axis", [(), [], range(0), np.array([], dtype=np.int64)])
def test_move_axis_empty(axis):
    # An empty axis means no reduction — return the input unchanged.
    array = np.arange(12.0).reshape(3, 4)
    result = move_mean(array, window=2, axis=axis)
    assert_array_equal(result, array)

    with pytest.raises(ValueError, match="cannot be empty"):
        move_corr(array, array, window=2, axis=axis)


def test_numerical_issues_float32_move_mean_1(rs):
    arr = (rs.random(1000) * 1e13).astype(np.float32)
    result = move_mean(arr, window=1)
    assert_allclose(result, arr)


def test_numerical_issues_float32_move_sum_100(rs):
    # Does running over a repeated array accumulate any errors, compared to just running
    # over one of the tiles?
    arr = np.tile((rs.rand(10) * 1e13).astype(np.float32), 100)
    result = move_sum(arr, window=10)
    expected = np.sum(arr[:10])
    assert result[-1] == expected, result[-1] - expected


def _hard_variance_inputs():
    """Inputs whose moving variance a sum-of-squares formula gets wrong (#990), each as
    `(a, b)` for the two-variable functions."""
    rs = np.random.RandomState(0)
    n = 400
    noise = rs.standard_normal((4, n))
    offset = 1.75e9 + noise[0]
    yield "offset", offset, offset + noise[1]
    small = noise[0].copy()
    yield (
        "offset_float32",
        (1e4 + small).astype(np.float32),
        (1e4 + small + noise[1]).astype(np.float32),
    )
    outlier = noise[0].copy()
    outlier[0] = 1e9
    outlier[150] = -1e12
    yield "outlier", outlier, outlier + noise[1]
    level = noise[0].copy()
    level[: n // 2] += 1e8
    yield "level_change", level, level * 0.5 + noise[1]
    contraction = noise[0].copy()
    contraction[: n // 2] *= 1e7
    yield "scale_contraction", contraction, contraction * 0.5 + noise[1]


def _two_pass_moments(a, b, window, min_count):
    """Each window's sample variances of `a` and `b` and their sample covariance,
    from deviations about the window's own mean, in float64; NaN below `min_count`."""
    var_a, var_b, cov = (np.full(len(a), np.nan) for _ in range(3))
    for i in range(len(a)):
        wa = a[max(i - window + 1, 0) : i + 1].astype(np.float64)
        wb = b[max(i - window + 1, 0) : i + 1].astype(np.float64)
        if len(wa) < max(min_count, 2):
            continue
        da = wa - wa.mean()
        db = wb - wb.mean()
        var_a[i] = da @ da / (len(wa) - 1)
        var_b[i] = db @ db / (len(wa) - 1)
        cov[i] = da @ db / (len(wa) - 1)
    return var_a, var_b, cov


@pytest.mark.parametrize(
    "name,a,b",
    list(_hard_variance_inputs()),
    ids=[name for name, *_ in _hard_variance_inputs()],
)
@pytest.mark.parametrize("window,min_count", [(20, 20), (20, 3), (100, 100)])
def test_move_variance_cancellation(name, a, b, window, min_count):
    """Values large relative to their spread, and an outlier, level change or scale
    contraction leaving the window, give each window's two-pass moments.

    A raw sum-of-squares formula cancels on the first, and the error it takes on from
    the others persists after they've left the window (#990)."""
    var_a, var_b, cov = _two_pass_moments(a, b, window, min_count)
    rtol = 1e-4 if a.dtype == np.float32 else 1e-9
    kwargs = dict(window=window, min_count=min_count)
    assert_allclose(nb.move_var(a, **kwargs), var_a, rtol=rtol)
    assert_allclose(nb.move_std(a, **kwargs), np.sqrt(var_a), rtol=rtol)
    assert_allclose(
        nb.move_corr(a, b, **kwargs), cov / np.sqrt(var_a * var_b), atol=rtol
    )


@pytest.mark.parametrize("window,min_count", [(20, 20), (20, 3)])
@pytest.mark.parametrize("where", ["start", "middle", "end"])
def test_move_variance_hands_over_anywhere_in_a_row(rs, where, window, min_count):
    """The kernels run on raw sums until a step loses precision, and hand the rest of
    the row to the shifted sums from that step. The step can be anywhere in a row."""
    n = 200
    a, noise = rs.standard_normal((2, n))
    # An outlier fails the check on the step it leaves the window.
    if where == "start":
        a += 1.75e9
    elif where == "middle":
        a[n // 2] = 1e9
    else:
        a[n - 1 - window] = 1e9
    b = a * 0.5 + noise
    var_a, var_b, cov = _two_pass_moments(a, b, window, min_count)
    kwargs = dict(window=window, min_count=min_count)
    assert_allclose(nb.move_var(a, **kwargs), var_a, rtol=1e-9)
    assert_allclose(nb.move_std(a, **kwargs), np.sqrt(var_a), rtol=1e-9)
    assert_allclose(
        nb.move_corr(a, b, **kwargs), cov / np.sqrt(var_a * var_b), atol=1e-9
    )


@pytest.mark.filterwarnings("ignore:invalid value:RuntimeWarning")
def test_move_variance_recovers_after_inf_beside_nan(rs):
    """An infinity followed by a NaN hands over to the shifted sums, which have to
    recover once the infinity leaves."""
    a, b = rs.standard_normal((2, 60))
    expected_var = nb.move_var(a, window=5)
    expected_corr = nb.move_corr(a, b, window=5)
    a[20] = np.inf
    a[21] = np.nan
    assert_allclose(nb.move_var(a, window=5)[26:], expected_var[26:])
    assert_allclose(nb.move_std(a, window=5)[26:], np.sqrt(expected_var[26:]))
    assert_allclose(nb.move_corr(a, b, window=5)[26:], expected_corr[26:])
    assert np.isnan(nb.move_var(a, window=5)[20:26]).all()


def test_move_variance_after_outlier_leaves_a_lone_value():
    """An outlier swamps a value beside it in the running sums, so the value left alone
    in the window once the outlier leaves has to be read again."""
    a = np.array([1e16, np.nan, 0.3, np.nan, np.nan, 0.4, 0.5, 0.7])
    expected = [np.var([0.3, 0.4], ddof=1), np.var([0.4, 0.5], ddof=1)]
    result = nb.move_var(a, window=4, min_count=2)
    assert_allclose(result[5:7], expected)
    b = np.array([1.0, np.nan, 0.5, np.nan, np.nan, 0.8, 0.6, 0.1])
    result = nb.move_corr(a, b, window=6, min_count=3)
    assert_allclose(
        result[7], np.corrcoef([0.3, 0.4, 0.5, 0.7], [0.5, 0.8, 0.6, 0.1])[0, 1]
    )


@pytest.mark.filterwarnings("ignore:(overflow|invalid value):RuntimeWarning")
@pytest.mark.parametrize("value", [np.inf, -np.inf, 1e200, np.finfo(np.float64).min])
def test_move_variance_recovers_after_overflow(rs, value):
    """A value whose square overflows affects only the windows it is in."""
    a, b = rs.standard_normal((2, 60))
    expected_var = nb.move_var(a, window=10)
    expected_corr = nb.move_corr(a, b, window=10)
    a[[20, 23]] = value
    assert_allclose(nb.move_var(a, window=10)[33:], expected_var[33:])
    assert_allclose(nb.move_corr(a, b, window=10)[33:], expected_corr[33:])
    assert not np.isfinite(nb.move_var(a, window=10)[20:33]).any()


@pytest.mark.filterwarnings("ignore:overflow encountered:RuntimeWarning")
def test_move_corr_overflowing_variances():
    """Values whose squared deviations overflow give NaN rather than a finite
    correlation computed from infinite variances."""
    rs = np.random.RandomState(0)
    a = rs.standard_normal(50) * 1e200
    b = rs.standard_normal(50) * 1e200
    assert np.isnan(nb.move_corr(a, b, window=10)).all()


def slow_move_mean(a, window, min_count=None, axis=-1):
    "Slow move_mean for unaccelerated dtype"
    return move_func(np.nanmean, a, window, min_count, axis=axis)


def functions():
    yield move_mean, slow_move_mean


@pytest.mark.parametrize("func,func0", list(functions()))
def test_numerical_results_identical(func, func0):
    "Test that the numbagg function matches a slow reference implementation."
    fmt = (
        "\nfunc %s | window %d | min_count %s | input %s (%s) | shape %s | "
        "axis %s | order %s\n"
    )
    fmt += "\nInput array:\n%s\n"
    func_name = func.__name__
    decimal = 5
    for i, a in enumerate(arrays(func_name)):
        if a.size >= 1_000:
            continue
        axes = range(-1, a.ndim)
        for axis in axes:
            # Inclusive of `a.shape[axis]`: `test_move_mean_window` pins
            # `shape[axis] + 1` as the first rejected window, so the full-length
            # window is the largest accepted one and its results need checking
            # too. It's also the only case where the steady-state part of the
            # kernel loop — the positions at or past `window` — never runs.
            windows = range(1, a.shape[axis] + 1)
            for window in windows:
                min_counts = list(range(1, window + 1)) + [None]
                for min_count in min_counts:
                    actual = func(a, window=window, min_count=min_count, axis=axis)
                    desired_a = a.astype(np.float32) if a.dtype == np.float16 else a
                    desired = func0(desired_a, window, min_count, axis=axis)
                    tup = (
                        func_name,
                        window,
                        str(min_count),
                        "a" + str(i),
                        str(a.dtype),
                        str(a.shape),
                        str(axis),
                        array_order(a),
                        a,
                    )
                    err_msg = fmt % tup
                    np.testing.assert_array_almost_equal(
                        actual, desired, decimal, err_msg
                    )
                    err_msg += "\n dtype mismatch %s %s"
                    da = actual.dtype
                    dd = desired.dtype
                    # don't require an exact dtype match, since we don't care
                    # about endianness of the result
                    assert da.kind == dd.kind, err_msg % (da, dd)
                    assert da.itemsize == dd.itemsize, err_msg % (da, dd)


# magic utility functions ---------------------------------------------------


def move_func(func, a, window, min_count=None, axis=-1, **kwargs):
    "Generic moving window function implemented with a python loop."
    a = np.asarray(a)
    if min_count is None:
        mc = window
    else:
        mc = min_count
        if mc > window:
            msg = "min_count (%d) cannot be greater than window (%d)"
            raise ValueError(msg % (mc, window))
        elif mc <= 0:
            raise ValueError("`min_count` must be greater than zero.")
    if a.ndim == 0:
        raise ValueError("moving window functions require ndim > 0")
    if axis is None:
        raise ValueError("An `axis` value of None is not supported.")
    if window < 1:
        raise ValueError("`window` must be at least 1.")
    if window > a.shape[axis]:
        raise ValueError("`window` is too long.")
    if issubclass(a.dtype.type, np.inexact):
        y = np.empty_like(a)
    else:
        y = np.empty(a.shape)
    idx1 = [slice(None)] * a.ndim
    idx2: list[Any] = list(idx1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(a.shape[axis]):
            win = min(window, i + 1)
            idx1[axis] = slice(i + 1 - win, i + 1)
            idx2[axis] = i
            y[tuple(idx2)] = func(a[tuple(idx1)], axis=axis, **kwargs)
    idx = _mask(a, window, mc, axis)
    y[idx] = np.nan
    return y


def _mask(a, window, min_count, axis):
    n = (a == a).cumsum(axis)
    idx1_ = [slice(None)] * a.ndim
    idx2_ = [slice(None)] * a.ndim
    idx3_ = [slice(None)] * a.ndim
    idx1_[axis] = slice(window, None)
    idx2_[axis] = slice(None, -window)
    idx3_[axis] = slice(None, window)
    idx1 = tuple(idx1_)
    idx2 = tuple(idx2_)
    idx3 = tuple(idx3_)
    nidx1 = n[idx1]
    nidx1 = nidx1 - n[idx2]
    idx = np.empty(a.shape, dtype=np.bool_)
    idx[idx1] = nidx1 < min_count
    idx[idx3] = n[idx3] < min_count
    return idx
