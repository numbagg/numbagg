import logging
import sys
from functools import partial
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import (
    assert_allclose,
    assert_array_almost_equal,
    assert_array_equal,
    assert_equal,
)

from numbagg import (
    AGGREGATION_FUNCS,
    OTHER_FUNCS,
    allnan,
    anynan,
    bfill,
    ffill,
    move_corrmatrix,
    move_mean,
    nanargmax,
    nanargmin,
    nancorrmatrix,
    nancount,
    nanmax,
    nanmean,
    nanmedian,
    nanmin,
    nanquantile,
    nanstd,
    nansum,
    nanvar,
)
from numbagg.moving_exp import move_exp_nanmean
from numbagg.test.conftest import COMPARISONS, _df_of_array
from numbagg.test.util import arrays

logger = logging.getLogger(__name__)


@pytest.mark.parametrize("func, reference", [(nanvar, np.nanvar), (nanstd, np.nanstd)])
@pytest.mark.parametrize("ddof", [0.5, np.float32(0.25), np.float64(1.5)])
@pytest.mark.parametrize("dtype", [np.int64, np.float32, np.float64])
def test_fractional_ddof(func, reference, ddof, dtype):
    a = np.arange(8, dtype=dtype).reshape(2, 4)
    if np.issubdtype(dtype, np.floating):
        a[0, 1] = np.nan
    result = func(a, axis=1, ddof=ddof)
    expected = reference(a, axis=1, ddof=ddof)
    assert result.dtype == expected.dtype
    assert_allclose(result, expected, rtol=1e-6)


@pytest.mark.parametrize(
    "func, reference",
    [
        (nansum, np.nansum),
        (nanmean, np.nanmean),
        (partial(nanvar, ddof=0), partial(np.nanvar, ddof=0)),
        (partial(nanstd, ddof=0), partial(np.nanstd, ddof=0)),
        (nanmax, np.nanmax),
        (nanmin, np.nanmin),
        (nanmedian, np.nanmedian),
        (partial(nanquantile, quantiles=0.25), partial(np.nanquantile, q=0.25)),
    ],
    ids=lambda f: getattr(f, "__name__", None) or f.func.__name__,
)
@pytest.mark.parametrize("axis", [None, 0, 1, (0, 1)])
def test_aggregation_accepts_list(func, reference, axis):
    # numpy's counterparts accept a list. Before #996 these raised `TypeError` or
    # `AttributeError`, depending on the decorator and the axis.
    data = [[1.0, np.nan, 3.0], [4.0, 5.0, 6.5]]
    result = func(data, axis=axis)
    expected = reference(data, axis=axis)
    assert type(result) is type(expected)
    assert np.shape(result) == np.shape(expected)
    assert np.asarray(result).dtype == np.asarray(expected).dtype
    assert_allclose(result, expected)


@pytest.mark.parametrize(
    "func, reference", [(nanargmax, np.nanargmax), (nanargmin, np.nanargmin)]
)
@pytest.mark.parametrize("axis", [None, 0, 1])
def test_argreduction_accepts_list(func, reference, axis):
    data = [[1.0, np.nan, 3.0], [4.0, 5.0, 0.5]]
    result = func(data, axis=axis)
    expected = reference(data, axis=axis)
    assert type(result) is type(expected)
    assert np.asarray(result).dtype == np.asarray(expected).dtype
    assert_array_equal(result, expected)


@pytest.mark.parametrize(
    "func",
    [
        nancount,
        anynan,
        allnan,
        partial(move_mean, window=2),
        partial(move_exp_nanmean, alpha=0.5),
        ffill,
        bfill,
        nancorrmatrix,
        partial(move_corrmatrix, window=2),
    ],
    ids=lambda f: getattr(f, "__name__", None) or f.func.__name__,
)
def test_accepts_list_like_array(func):
    # Functions without a direct numpy counterpart accept a list too, as the same
    # values in an array.
    data = [[1.0, np.nan, 3.0], [4.0, 5.0, 6.5]]
    expected = func(np.array(data))
    result = func(data)
    assert type(result) is type(expected)
    assert np.asarray(result).dtype == np.asarray(expected).dtype
    assert_array_equal(result, expected)


@pytest.mark.parametrize(
    "func",
    [partial(move_mean, window=2), partial(move_exp_nanmean, alpha=0.5), ffill, bfill],
    ids=lambda f: getattr(f, "__name__", None) or f.func.__name__,
)
def test_series_keeps_its_type(func):
    # Converting list input with `np.asarray` leaves a pandas object alone, so a
    # function that returned one for it still does.
    pd = pytest.importorskip("pandas")
    series = pd.Series([1.0, np.nan, 3.0, 4.0])
    result = func(series)
    assert isinstance(result, pd.Series)
    assert_array_equal(result.to_numpy(), func(series.to_numpy()))


@pytest.mark.parametrize("func", [ffill, bfill])
@pytest.mark.parametrize(
    "axis",
    [np.int64(1), np.array(1), (1,), [1], range(1, 2), np.array([1])],
    ids=["np-integer", "0d-array", "tuple", "list", "range", "1d-array"],
)
def test_fill_axis_spellings(func, axis):
    # `ffill`/`bfill` unpacked nothing, so a scalar axis worked but every sequence
    # spelling — including the length-1 tuple the moving functions have accepted
    # since #783 — reached `arr.shape[axis]` and raised `TypeError: tuple indices
    # must be integers or slices, not tuple`.
    array = np.arange(12.0).reshape(3, 4)
    array[1, 2] = np.nan

    assert_array_equal(func(array, axis=axis), func(array, axis=1))


@pytest.mark.parametrize("func", [ffill, bfill])
@pytest.mark.parametrize("axis", [(), (0, 1), [0, 1], range(2)])
def test_fill_axis_not_exactly_one(func, axis):
    # Filling is along a single axis, so anything else is an error — a stated one
    # rather than a `TypeError` from indexing `arr.shape` with a sequence.
    array = np.arange(12.0).reshape(3, 4)

    with pytest.raises(ValueError, match="exactly one axis can be passed"):
        func(array, axis=axis)


@pytest.mark.parametrize("func", [*AGGREGATION_FUNCS, *OTHER_FUNCS])
def test_pandas_frame_built_outside_benchmark(func, array):
    # Only the operation, not constructing its input frame, belongs in each round.
    with patch("numbagg.test.conftest._df_of_array", wraps=_df_of_array) as make_frame:
        run = COMPARISONS[func]["pandas"](array)
        make_frame.assert_called_once_with(array)
        run()
        run()
        make_frame.assert_called_once()


@pytest.mark.parametrize(
    "func",
    AGGREGATION_FUNCS,
)
@pytest.mark.parametrize("shape", [(2, 500)], indirect=True)
def test_aggregation_comparison(func, array):
    c = COMPARISONS[func]
    kwargs: dict = {}

    result = c["numbagg"](array, **kwargs)()
    expected = c["pandas"](array, **kwargs)()
    assert_allclose(result, expected)

    if c.get("bottleneck"):
        expected = c["bottleneck"](array, **kwargs)()
        assert_allclose(result, expected)

    if c.get("numpy"):
        expected = c["numpy"](array, **kwargs)()
        assert_allclose(result, expected)


@pytest.mark.parametrize("limit", [1, 3, None])
@pytest.mark.parametrize(
    "func",
    [
        ffill,
        bfill,
    ],
)
def test_fill_comparison(func, array, limit):
    c = COMPARISONS[func]
    kwargs = dict(limit=limit)

    result = c["numbagg"](array, **kwargs)()
    expected = c["pandas"](array, **kwargs)()
    assert_allclose(result, expected)

    if c.get("bottleneck"):
        expected = c["bottleneck"](array, **kwargs)()
        assert_allclose(result, expected)

    if c.get("numpy"):
        expected = c["numpy"](array, **kwargs)()
        assert_allclose(result, expected)


@pytest.mark.parametrize("quantiles", [0.5, [0.25, 0.75]])
def test_quantile_comparison(array, quantiles):
    c = COMPARISONS[nanquantile]
    kwargs = dict(quantiles=quantiles)

    result = c["numbagg"](array, **kwargs)()
    # Both wrappers close over the same `array`, so a second identical call
    # must produce the same result — a regression guard against nanquantile
    # mutating its input (#251).
    assert_allclose(result, c["numbagg"](array, **kwargs)())
    expected = c["pandas"](array, **kwargs)().values
    assert_allclose(result, expected)

    if c.get("bottleneck"):
        expected = c["bottleneck"](array, **kwargs)()
        assert_allclose(result, expected)

    if c.get("numpy"):
        expected = c["numpy"](array, **kwargs)()
        assert_allclose(result, expected)


def slow_count(x, axis=None):
    return np.sum(~np.isnan(x), axis=axis)


def functions():
    # TODO: test tuple axes
    yield nansum, np.nansum, np.inf
    yield nanmax, np.nanmax, np.inf
    yield nanargmin, np.nanargmin, np.inf
    yield nanargmax, np.nanargmax, np.inf
    yield nanmin, np.nanmin, np.inf
    yield nanmean, np.nanmean, 5
    yield nanmean, np.nanmean, 1
    yield nanstd, partial(np.nanstd, ddof=1), 5
    yield nanvar, partial(np.nanvar, ddof=1), 5
    # yield anynan, bn.anynan, np.inf
    # yield allnan, bn.allnan, np.inf
    yield nancount, slow_count, np.inf
    yield nanquantile_list, np_nanquantile_list, 5
    yield nanquantile_scalar, np_nanquantile_scalar, 5


QUANTILES = [0.25, 0.75]


def nanquantile_list(x, axis):
    return nanquantile(x, QUANTILES, axis=axis)


def np_nanquantile_list(x, axis):
    if x.size == 0:
        # numpy's `nanquantile` short-circuits empty input to `np.nanmean(a, axis)`,
        # which drops the quantile axis. numbagg keeps it, returning all-NaN float64
        # with the quantiles first.
        reduced = np.nanmean(x, axis=axis)
        return np.full((len(QUANTILES), *np.shape(reduced)), np.nan)
    result = np.nanquantile(x, QUANTILES, axis=axis)
    # numpy reduces along an axis with `np.apply_along_axis`, which takes the output
    # dtype from the first 1-D slice. An all-NaN slice returns NaN in the input dtype,
    # so float32 input whose first slice is all-NaN comes back float32; any other
    # float32 input gives float64, as numbagg does.
    return result.astype(np.float64) if result.dtype == np.float32 else result


def nanquantile_scalar(x, axis):
    return nanquantile(x, 0.5, axis=axis)


def np_nanquantile_scalar(x, axis):
    return np.nanquantile(x, 0.5, axis=axis)


@pytest.mark.filterwarnings("ignore:Degrees of freedom <= 0 for slice")
@pytest.mark.filterwarnings("ignore:All-NaN slice encountered")
@pytest.mark.filterwarnings("ignore:Mean of empty slice")
@pytest.mark.filterwarnings("ignore:invalid value encountered")
@pytest.mark.parametrize("numbagg_func,comp_func,decimal", list(functions()))
def test_numerical_results_identical(numbagg_func, comp_func, decimal):
    msg = "\nfunc %s | input %s (%s) | shape %s | axis %s\n"
    msg += "\nInput array:\n%s\n"
    # Raising the same error on both sides passes without a comparison, so a pair
    # whose call is broken — e.g. a wrapper that doesn't accept `axis` — would pass
    # every case untested. Count the cases that compared results.
    compared = 0
    for i, arr in enumerate(arrays(numbagg_func.__name__)):
        for axis in list(range(-arr.ndim, arr.ndim)) + [None]:
            with np.errstate(invalid="ignore"):
                desiredraised = False
                desired_arr = arr.copy()
                if desired_arr.dtype == np.float16:
                    # don't use float16 for computation
                    desired_arr = desired_arr.astype(np.float32)
                try:
                    desired = comp_func(desired_arr, axis=axis)
                except Exception as err:
                    desired = str(err)
                    desiredraised = True
                actualraised = False
                try:
                    actual = numbagg_func(arr.copy(), axis=axis)
                except Exception as err:
                    if not desiredraised:
                        raise
                    actual = str(err)
                    actualraised = True
            if actualraised and desiredraised:
                if actual == "All-NaN slice encountered" and desired in [
                    "attempt to get argmin of an empty sequence",
                    "attempt to get argmax of an empty sequence",
                ]:
                    logger.info(
                        "Different error messages because of numpy 2.0. This is fine atm."
                    )
                else:
                    assert desired == actual

            elif desiredraised and hasattr(actual, "size") and actual.size == 0:
                # there are no array values, so don't worry about not raising
                pass
            else:
                assert actualraised == desiredraised

                compared += 1
                actual = np.asarray(actual)
                desired = np.asarray(desired)

                tup = (
                    numbagg_func.__name__,
                    "a" + str(i),
                    str(arr.dtype),
                    str(arr.shape),
                    str(axis),
                    arr,
                )
                err_msg = msg % tup
                if (decimal < np.inf) and (np.isfinite(arr).sum() > 0):
                    assert_array_almost_equal(actual, desired, decimal, err_msg)
                else:
                    assert_array_equal(actual, desired, err_msg)

                # Windows seems generate int64 vs. int32 differently with `nancount`
                # This would be very low priority to fix; skipping for the moment.
                if numbagg_func.__name__ == "nancount" and sys.platform == "win32":
                    continue
                err_msg += "\n dtype mismatch %s %s"
                da = actual.dtype
                dd = desired.dtype
                assert_equal(da, dd, err_msg % (da, dd))

    assert compared > 0, "no case compared results; check the pair accepts `axis`"


@pytest.mark.parametrize(
    "func",
    [lambda x: nanquantile(x, 0.5), nanmedian],
    ids=["nanquantile", "nanmedian"],
)
def test_nanquantile_scalar_keeps_float32(func):
    x = np.arange(10, dtype=np.float32)
    assert func(x).dtype == np.float32


@pytest.mark.parametrize(
    "quantiles",
    [
        0.5,
        1,
        np.float64(0.5),
        np.float32(0.5),
        np.array(0.5),
        np.array(0.5, dtype=np.float32),
        [0.25, 0.75],
        np.array([0.25, 0.75], dtype=np.float32),
        np.array([0, 1]),
    ],
    ids=repr,
)
@pytest.mark.parametrize("input_dtype", [np.float32, np.float16])
def test_nanquantile_result_dtype(quantiles, input_dtype):
    x = np.arange(10, dtype=input_dtype)
    result = nanquantile(x, quantiles)
    expected = np.nanquantile(x, quantiles)
    expected_dtype = expected.dtype
    # Deliberate deviation: where numpy returns float16, numbagg returns float32,
    # as its other float-valued functions do; it has no float16 loops.
    if expected_dtype == np.float16:
        expected_dtype = np.dtype(np.float32)
    assert result.dtype == expected_dtype
    assert_allclose(result, np.nanquantile(x.astype(np.float64), quantiles))


@pytest.mark.parametrize(
    "func",
    [
        pytest.param(lambda m, x, axis: m.nanquantile(x, 0.5, axis=axis), id="q=0.5"),
        pytest.param(lambda m, x, axis: m.nanquantile(x, 1, axis=axis), id="q=1"),
        pytest.param(
            lambda m, x, axis: m.nanquantile(x, np.array(0.5), axis=axis),
            id="q=array(0.5)",
        ),
        pytest.param(
            lambda m, x, axis: m.nanquantile(x, [0.5], axis=axis), id="q=[0.5]"
        ),
        pytest.param(lambda m, x, axis: m.nanmedian(x, axis=axis), id="median"),
    ],
)
@pytest.mark.parametrize(
    "shape, axis", [((4,), None), ((4,), 0), ((2, 3), None), ((2, 3), (0, 1))]
)
@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int64])
def test_nanquantile_result_type(func, shape, axis, dtype):
    # A full reduction with a scalar quantile returns a numpy scalar, as numpy does.
    import numbagg

    x = np.arange(np.prod(shape)).reshape(shape).astype(dtype)
    result = func(numbagg, x, axis)
    expected = func(np, x, axis)
    assert type(result) is type(expected)
    assert np.shape(result) == np.shape(expected)
    assert_allclose(result, expected)


def test_nanquantile_out_returns_array():
    # With `out`, which carries the gufunc's quantile axis, the result stays a view
    # of it rather than becoming a scalar.
    x = np.arange(4.0)
    out = np.empty(1)
    result = nanquantile(x, 0.5, out=out)
    assert isinstance(result, np.ndarray)
    assert np.shares_memory(result, out)
    assert result == 1.5


def test_nanquantile_float32_keeps_quantile_precision():
    # The quantile stays float64 in the float32 loop: as float32, 0.3 would be
    # 0.30000001, putting the rank just past 3 and returning a sliver above 0.
    x = (np.arange(11) % 3).astype(np.float32)
    assert nanquantile(x, 0.3) == 0.0


@pytest.mark.parametrize("axis", [None, -1, 1, (1, 2), (0,), (-1, -2), [1, 2], [0]])
@pytest.mark.parametrize("quantiles", [0.5, [0.25, 0.75]])
def test_nanquantile(axis, quantiles):
    arr = np.arange(60).reshape(3, 4, 5).astype(np.float64)

    result = nanquantile(arr, quantiles, axis=axis)
    expected = np.nanquantile(arr, quantiles, axis=axis)

    assert_array_almost_equal(result, expected)


@pytest.mark.parametrize(
    "func",
    [nancount, nansum, nanmean, nanvar, nanstd, nanmax, nanmin, nanargmax, nanargmin],
)
@pytest.mark.parametrize("axis", [[1, 2], [0], [-1, -2]])
def test_aggregation_list_axis(func, axis):
    # dask passes `axis` as a list, which numpy also accepts.
    arr = np.arange(60).reshape(3, 4, 5).astype(np.float64)

    assert_array_equal(func(arr, axis=axis), func(arr, axis=tuple(axis)))


@pytest.mark.parametrize(
    "func",
    [
        nancount,
        nansum,
        nanmean,
        nanvar,
        nanstd,
        nanmedian,
        nanmax,
        nanmin,
        nanargmax,
        nanargmin,
    ],
)
@pytest.mark.parametrize(
    ("axis", "equivalent"),
    [
        (np.int64(1), 1),
        (np.array(1), 1),
        (range(1, 3), (1, 2)),
        (np.array([1, 2]), (1, 2)),
    ],
    ids=["np-integer", "0d-array", "range", "1d-array"],
)
def test_axis_spellings(func, axis, equivalent):
    # numpy takes `SupportsIndex | Sequence[SupportsIndex]`, so a numpy integer or a
    # 0-d array is a single axis, while a range or a 1-d array is a set of them.
    arr = np.arange(60).reshape(3, 4, 5).astype(np.float64)

    assert_array_equal(func(arr, axis=axis), func(arr, axis=equivalent))


@pytest.mark.parametrize(
    "quantiles", [-0.5, [0.25, -0.75], [1.5], [0.5, 1.5], np.nan, [0.5, np.nan]]
)
def test_nanquantile_errors(quantiles):
    array = np.random.rand(10, 10)
    with pytest.raises(ValueError, match="quantiles must be in the range"):
        nanquantile(array, quantiles)


@pytest.mark.parametrize("axis", [None, 0, 1])
def test_nanquantile_0d_array_quantile(axis):
    # A 0-d array is a scalar quantile, so it drops the quantile axis as a float does
    arr = np.random.default_rng(0).random((10, 10))
    result = nanquantile(arr, np.array(0.5), axis=axis)
    assert_allclose(result, np.nanquantile(arr, np.array(0.5), axis=axis))
    assert_array_equal(result, nanquantile(arr, 0.5, axis=axis))


@pytest.mark.parametrize("axis", [None, 0, 1])
def test_nanquantile_multidimensional_quantiles(axis):
    arr = np.array([[1.0, 2.0, np.nan, 4.0], [5.0, 6.0, 7.0, 8.0]])
    quantiles = np.array([[0.0, 0.25, 0.5], [0.75, 0.9, 1.0]])
    result = nanquantile(arr, quantiles, axis=axis)
    assert_allclose(result, np.nanquantile(arr, quantiles, axis=axis))


def test_nanquantile_2d_quantiles_multiple_axes():
    arr = np.arange(24.0).reshape(2, 3, 4)
    quantiles = np.array([[0.0, 0.25], [0.75, 1.0]])
    # NumPy 2.5's _ureduce passes axis=-1 for a tuple of axes, so
    # _nanquantile_ureduce_func moves axes [-1, 0] instead of both quantile
    # axes. Use np.quantile on finite data to keep the quantile axes first.
    result = nanquantile(arr, quantiles, axis=(0, 2))
    assert_allclose(result, np.quantile(arr, quantiles, axis=(0, 2)))


def test_nanquantile_rejects_higher_dimensional_quantiles():
    arr = np.arange(4.0)
    quantiles = np.full((2, 2, 2), 0.5)
    with pytest.raises(ValueError):
        np.nanquantile(arr, quantiles)
    with pytest.raises(ValueError):
        nanquantile(arr, quantiles)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_nanmedian_infinite_values(dtype):
    a = np.array(
        [
            [1, 2, np.inf],
            [1, np.nan, np.inf],
            [np.inf, np.nan, np.nan],
            [-np.inf, -np.inf, 3],
            [-np.inf, np.nan, np.inf],
        ],
        dtype=dtype,
    )
    result = nanmedian(a, axis=-1)
    with np.errstate(invalid="ignore"):  # averaging opposite infinities
        expected = np.nanmedian(a, axis=-1)
    assert result.dtype == expected.dtype
    assert_array_equal(result, expected)


def test_nanquantile_no_valid_obs():
    array = np.full((10, 10), np.nan)
    result = nanquantile(array, 0.5)
    assert np.isnan(result)


@pytest.mark.parametrize(
    ("values", "quantile"),
    [
        # numpy returns NaN for these: its interpolation computes `inf - inf`, or
        # multiplies an infinite difference by a zero weight
        ([-np.inf, 1.0, 2.0], 0.0),
        ([np.inf], 0.5),
        ([np.inf, np.inf, 1.0], 0.5),
        ([1.0, 2.0, np.inf], 0.5),
        ([1.0, 2.0, np.inf], 0.75),
        ([1.0, 2.0, np.inf], 1.0),
        ([1.0, np.inf], 0.5),
        ([np.inf, np.nan], 0.5),
        ([-np.inf, np.inf], 0.5),
        ([-np.inf, -np.inf, 3.0], 0.5),
        ([-np.inf, 1.0, 2.0], 0.1),
        # finite values whose gap overflows to `inf` at a whole-number rank
        ([-1.7e308, -1e308, 1.7e308], 0.5),
        (np.array([-3.4e38, -1e38, 3.4e38], dtype=np.float32), 0.5),
        # ...and an infinity for these
        ([-np.inf, 1.0, 2.0], 0.3),
        ([-np.inf, 1.0, 2.0], 0.25),
        ([-np.inf, 5.0], 0.5),
        ([1.0, 2.0, np.inf], 0.6),
    ],
)
# numpy warns computing `inf - inf` and `inf * 0`, and when a finite gap overflows
@pytest.mark.filterwarnings("ignore:invalid value encountered")
@pytest.mark.filterwarnings("ignore:overflow encountered")
def test_nanquantile_infinite_values(values, quantile):
    arr = np.array(values)

    assert_array_equal(nanquantile(arr, quantile), np.nanquantile(arr, quantile))


@pytest.mark.parametrize(
    ("values", "quantile"),
    [
        # numpy takes the element at an integer quantile's rank rather than
        # interpolating, so these are exact where `0.0` and `1.0` give NaN
        ([1.0, np.inf], 0),
        ([-np.inf, 1.0, 2.0], 0),
        ([1.0, 2.0, np.inf], 1),
        ([1.0, np.nan, np.inf], True),
        (np.array([1, 2, np.inf], dtype=np.float32), np.array([0, 1])),
        ([[np.nan, np.inf, 1.0], [np.nan, np.nan, np.nan]], [[1, 0]]),
        # ...and keep an integer or bool input's dtype
        (np.array([1, 5, 3]), 1),
        (np.array([1, 5, 3]), [0, 1]),
        (np.array([1, 5, 3], dtype=np.uint8), np.array([1, 0], dtype=np.int8)),
        (np.array([2**60 + 1, 2**60 + 3]), 1),
        (np.array([True, False]), 0),
        # an empty integer quantile array gives an empty result
        ([1.0, 2.0], np.array([], dtype=int)),
    ],
)
@pytest.mark.filterwarnings("ignore:All-NaN slice encountered")
def test_nanquantile_integer_quantiles(values, quantile):
    arr = np.asarray(values)
    result = nanquantile(arr, quantile, axis=-1)
    reference_quantile = quantile
    if (
        isinstance(quantile, int)
        and arr.dtype.kind == "f"
        and "2.0.0" <= np.lib.NumpyVersion(np.__version__) < "2.4.1"
    ):
        # A NumPy quirk numbagg doesn't copy: on these versions `nanquantile` in
        # `numpy/lib/_nanfunctions_impl.py` casts a Python `int` or `bool` quantile to
        # a float input's dtype ("Use dtype of array if possible"), so `0` interpolates
        # like `0.0` and gives NaN next to an infinity, while `np.int64(0)` or `[0]`
        # takes the element. NumPy 1.26 and 2.4.1+ take the element for both, so
        # numbagg keeps that one answer and the reference uses a NumPy integer.
        reference_quantile = np.asarray(quantile)
    expected = np.nanquantile(arr, reference_quantile, axis=-1)

    assert_array_equal(result, expected)
    assert result.dtype == expected.dtype


def test_wraps():
    assert move_exp_nanmean.__name__ == "move_exp_nanmean"
    assert move_exp_nanmean.__repr__() == "numbagg.move_exp_nanmean"
    assert "Exponentially" in move_exp_nanmean.__doc__  # type: ignore


class TestAllnanAnynanEdgeCases:
    """Tests for allnan/anynan edge cases that require output initialization."""

    def test_allnan_all_nans(self):
        """allnan returns True when all values are NaN."""
        arr = np.array([np.nan, np.nan, np.nan])
        assert allnan(arr)

    def test_allnan_single_nan(self):
        """allnan returns True for a single NaN value."""
        arr = np.array([np.nan])
        assert allnan(arr)

    def test_allnan_no_nans(self):
        """allnan returns False when no values are NaN."""
        arr = np.array([1.0, 2.0, 3.0])
        assert not allnan(arr)

    def test_allnan_mixed(self):
        """allnan returns False when some values are NaN."""
        arr = np.array([np.nan, 1.0, np.nan])
        assert not allnan(arr)

    def test_anynan_no_nans(self):
        """anynan returns False when no values are NaN."""
        arr = np.array([1.0, 2.0, 3.0])
        assert not anynan(arr)

    def test_anynan_single_non_nan(self):
        """anynan returns False for a single non-NaN value."""
        arr = np.array([1.0])
        assert not anynan(arr)

    def test_anynan_all_nans(self):
        """anynan returns True when all values are NaN."""
        arr = np.array([np.nan, np.nan, np.nan])
        assert anynan(arr)

    def test_anynan_mixed(self):
        """anynan returns True when some values are NaN."""
        arr = np.array([1.0, np.nan, 3.0])
        assert anynan(arr)

    def test_allnan_2d_axis(self):
        """allnan works correctly with axis parameter on 2D arrays."""
        arr = np.array([[np.nan, np.nan], [1.0, np.nan], [np.nan, np.nan]])
        result = allnan(arr, axis=1)
        expected = np.array([True, False, True])
        assert_array_equal(result, expected)

    def test_anynan_2d_axis(self):
        """anynan works correctly with axis parameter on 2D arrays."""
        arr = np.array([[1.0, 2.0], [1.0, np.nan], [3.0, 4.0]])
        result = anynan(arr, axis=1)
        expected = np.array([False, True, False])
        assert_array_equal(result, expected)

    def test_allnan_zero_length_axis(self):
        """allnan is vacuously True over a zero-length axis, matching numpy.

        The sharpest test of the output initialization this class covers: with no
        elements to iterate, `out[0] = True` is the only statement the kernel runs,
        so the result comes entirely from the initialization rather than from the
        loop. Every other case here has at least one element and can be satisfied
        by the loop writing `out[0]` itself.
        """
        arr = np.empty((3, 0))

        result = allnan(arr, axis=1)

        assert_array_equal(result, np.array([True, True, True]))
        assert_array_equal(result, np.all(np.isnan(arr), axis=1))

    def test_anynan_zero_length_axis(self):
        """anynan is vacuously False over a zero-length axis, matching numpy."""
        arr = np.empty((3, 0))

        result = anynan(arr, axis=1)

        assert_array_equal(result, np.array([False, False, False]))
        assert_array_equal(result, np.any(np.isnan(arr), axis=1))


@pytest.mark.parametrize(
    "numbagg_func,comp_func",
    [
        (nansum, np.nansum),
        (nanmean, np.nanmean),
        (nanmax, np.nanmax),
        (nanmin, np.nanmin),
        (nanmedian, np.nanmedian),
        (nanstd, partial(np.nanstd, ddof=1)),
        (nanvar, partial(np.nanvar, ddof=1)),
        (nancount, slow_count),
    ],
)
# The NaN below sits in a length-1 slice, so numpy's reference implementations warn on
# the degenerate reduction. numbagg returns the same values without warning.
@pytest.mark.filterwarnings("ignore:Degrees of freedom <= 0 for slice")
@pytest.mark.filterwarnings("ignore:All-NaN slice encountered")
@pytest.mark.filterwarnings("ignore:Mean of empty slice")
def test_aggregation_empty_tuple_axis(numbagg_func, comp_func):
    """`axis=()` reduces nothing, matching numpy rather than reducing everything.

    The aggregations used to hand an empty `axis` to `move_axes`, which flattened the
    array instead of adding the length-1 axis numpy reduces over — so `nansum(a,
    axis=())` returned the grand total rather than an array shaped like `a`. The
    moving functions have always treated `axis=()` as a no-op (`test_moving.py`),
    and `nanmax`/`nanmin` take a different code path that was already correct.
    """
    arr = np.arange(24).reshape(2, 3, 4).astype(np.float64)
    arr[0, 1, 2] = np.nan

    assert_allclose(numbagg_func(arr, axis=()), comp_func(arr, axis=()))


@pytest.mark.parametrize("quantiles", [0.5, [0.25, 0.75]])
@pytest.mark.filterwarnings("ignore:All-NaN slice encountered")
def test_nanquantile_empty_tuple_axis(quantiles):
    arr = np.arange(24).reshape(2, 3, 4).astype(np.float64)
    arr[0, 1, 2] = np.nan

    assert_allclose(
        nanquantile(arr, quantiles, axis=()), np.nanquantile(arr, quantiles, axis=())
    )


@pytest.mark.parametrize("func", [nanmax, nanmin])
@pytest.mark.parametrize(
    "values", [[-0.0, 0.0], [0.0, -0.0], [np.nan, -0.0, 0.0], [np.nan, 0.0, -0.0]]
)
def test_signed_zero_ties(func, values):
    # Equal values keep the first occurrence, so the sign of a zero tie follows
    # the input order. NumPy's own result here varies by version and platform, so
    # the expectation is stated directly rather than compared against NumPy.
    first_zero_negative = np.signbit(next(v for v in values if not np.isnan(v)))
    arr = np.array(values)
    result = func(arr)
    assert result == 0
    assert np.signbit(result) == first_zero_negative

    arr2d = np.array([values, values[::-1]])
    first_zero_negative_reversed = np.signbit(
        next(v for v in values[::-1] if not np.isnan(v))
    )
    assert_array_equal(
        np.signbit(func(arr2d, axis=1)),
        [first_zero_negative, first_zero_negative_reversed],
    )
