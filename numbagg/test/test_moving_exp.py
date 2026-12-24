from fractions import Fraction

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from numbagg import (
    MOVE_EXP_FUNCS,
    move_exp_nancorr,
    move_exp_nancount,
    move_exp_nancov,
    move_exp_nanmean,
    move_exp_nanstd,
    move_exp_nansum,
    move_exp_nanvar,
)

from .conftest import COMPARISONS, n_data_arrays


@pytest.mark.parametrize(
    "func",
    MOVE_EXP_FUNCS,
)
@pytest.mark.parametrize("alpha", [0.5, 0.1])
@pytest.mark.parametrize("shape", [(3, 500)], indirect=True)
def test_move_exp_comp(array, alpha, func):
    c = COMPARISONS[func]

    result = c["numbagg"](array, alpha=alpha)()
    expected = c["pandas"](array, alpha=alpha)()

    assert_allclose(result, expected)


@pytest.mark.parametrize(
    "func",
    [
        move_exp_nancount,
        move_exp_nanmean,
        move_exp_nanstd,
        move_exp_nansum,
        move_exp_nanvar,
    ],
)
def test_move_exp_min_weight(func):
    # Make an array of 25 values, with the first 5 being NaN, and then look at the final
    # 19. We can't look at the whole series, because `nanvar` will always return NaN for
    # the first value.
    array = np.ones(25)
    array[:5] = np.nan

    # min_weight of 0 should produce values everywhere
    result = np.sum(~np.isnan(func(array, min_weight=0.0, alpha=0.2))[6:])
    expected = 19
    assert result == expected
    result = np.sum(~np.isnan(func(array, min_weight=0.0, alpha=0.8))[6:])
    expected = 19
    assert result == expected

    result = np.sum(~np.isnan(func(array, min_weight=0.5, alpha=0.2))[6:])
    expected = 17
    assert result == expected
    result = np.sum(~np.isnan(func(array, min_weight=0.5, alpha=0.8))[6:])
    expected = 19
    assert result == expected

    result = np.sum(~np.isnan(func(array, min_weight=0.9, alpha=0.2))[6:])
    expected = 10
    assert result == expected
    result = np.sum(~np.isnan(func(array, min_weight=0.9, alpha=0.8))[6:])
    expected = 19
    assert result == expected

    # min_weight of 1 should never produce values
    result = np.sum(~np.isnan(func(array, min_weight=1.0, alpha=0.2))[6:])
    expected = 0
    assert result == expected
    result = np.sum(~np.isnan(func(array, min_weight=1.0, alpha=0.8))[6:])
    expected = 0
    assert result == expected


@pytest.mark.parametrize("func", [move_exp_nancorr, move_exp_nancov])
def test_move_exp_pairwise_min_weight(func):
    """Output is NaN until the weight of complete pairs reaches `min_weight`."""
    a1 = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    a2 = np.array([2.0, 4.0, np.nan, 7.0, 11.0])
    # With alpha=0.1 the weight decays by 0.9 each row and gains 0.1 only on a
    # complete pair, so row 2 adds nothing: 0.1, 0.19, 0.171, 0.2539, 0.32851.
    # Row 0 is a single observation, so it's undefined whatever the weight.
    alpha = 0.1

    result = func(a1, a2, alpha=alpha, min_weight=0.18)
    assert np.isnan(result[[0, 2]]).all()
    assert np.isfinite(result[[1, 3, 4]]).all()

    result = func(a1, a2, alpha=alpha, min_weight=0.3)
    assert np.isnan(result[:4]).all()
    assert np.isfinite(result[4])

    assert np.isnan(func(a1, a2, alpha=alpha, min_weight=0.8)).all()


@pytest.mark.parametrize("shape", [(10,), (200,)], indirect=True)
@pytest.mark.parametrize("alpha", [0.1, 0.5, 0.9])
@pytest.mark.parametrize("test_nans", [True, False])
def test_move_exp_min_weight_numerical(alpha: float, array, test_nans):
    if not test_nans:
        array = np.nan_to_num(array)
    # High alphas mean fast decays, mean initial weights are higher
    initial_weight = alpha
    weights = (
        np.array([(1 - alpha) ** (i - 1) for i in range(array.size, 0, -1)])
        * initial_weight
    )
    assert_allclose(weights[-1], initial_weight)
    # Fill weights with NaNs where array has them
    weights = np.where(np.isnan(array), np.nan, weights)

    # This is the weight of the final value
    weight = np.nansum(weights)

    # Run with min_weight slightly above the final value required, assert it doesn't let
    # it through
    result = move_exp_nanmean(array, alpha=alpha, min_weight=weight + 0.01)
    assert np.isnan(result[-1])

    # And with min_weight slightly below
    result = move_exp_nanmean(array, alpha=alpha, min_weight=weight - 0.01)
    assert not np.isnan(result[-1])


def test_move_exp_nancount_numeric():
    array = np.array([1, 0, np.nan, np.nan, 1, 0])

    result = move_exp_nancount(array, alpha=0.5)
    expected = np.array([1.0, 1.5, 0.75, 0.375, 1.1875, 1.59375])
    assert_allclose(result, expected)

    result = move_exp_nancount(array, alpha=0.25)
    expected = np.array([1.0, 1.75, 1.3125, 0.984375, 1.7382812, 2.3037109])
    assert_allclose(result, expected)


@pytest.mark.parametrize("alpha", [0.1, 0.5, 0.9])
def test_move_exp_nancount_nansum(alpha):
    # An array with NaNs & 1s should be the same for count & sum
    array = np.array([1, 1, np.nan, np.nan, 1, 1])

    result = move_exp_nancount(array, alpha=alpha)
    expected = move_exp_nansum(array, alpha=alpha)
    assert_allclose(result, expected)


@pytest.mark.parametrize("alpha", [0.1, 0.5, 0.9])
def test_move_exp_nancount_zero_before_observations(alpha):
    # nancount returns 0.0 before any observations (with min_weight=0), not NaN.
    # This differs from nansum which returns NaN. The semantic difference:
    # - count of zero observations = 0 (a valid count)
    # - sum of zero observations = undefined (NaN)
    array = np.array([np.nan, np.nan, 1.0, np.nan, 1.0])

    result = move_exp_nancount(array, alpha=alpha, min_weight=0.0)

    # First two positions have zero observations, count is 0.0
    assert result[0] == 0.0
    assert result[1] == 0.0
    # After first observation, count becomes positive
    assert result[2] == 1.0

    # All-NaN case: count is 0.0 throughout
    array_all_nan = np.array([np.nan, np.nan, np.nan, np.nan])
    result = move_exp_nancount(array_all_nan, alpha=alpha, min_weight=0.0)
    expected = np.array([0.0, 0.0, 0.0, 0.0])
    assert_array_equal(result, expected)

    # Contrast with nansum which returns NaN for all-NaN input
    sum_result = move_exp_nansum(array_all_nan, alpha=alpha, min_weight=0.0)
    assert all(np.isnan(sum_result))


@pytest.mark.parametrize(
    "func_n",
    [
        # Functions that are variance-like
        (move_exp_nanvar, 1),
        (move_exp_nanstd, 1),
        (move_exp_nancov, 2),
        (move_exp_nancorr, 2),
    ],
)
@pytest.mark.parametrize("alpha", [0.1, 0.5, 0.9])
def test_move_exp_nans_var(func_n, alpha):
    # This test is related to producing values with `move_exp_nancorr` on arrays with
    # `[0.9, np.nan]`, when we shouldn't. We could probably replace some of it with
    # property testing.

    func, n = func_n

    array = np.array([np.nan, np.nan])
    result = np.isnan(func(*[array] * n, alpha=alpha))
    expected = np.array([True, True])
    assert_allclose(result, expected)

    array = np.array([5.0, np.nan])
    result = np.isnan(func(*[array] * n, alpha=alpha))
    expected = np.array([True, True])
    assert_allclose(result, expected)

    array = np.array([1.0, np.nan, 2.0])
    result = np.isnan(func(*[array] * n, alpha=alpha))
    expected = np.array([True, True, False])
    assert_allclose(result, expected)

    array = np.array([1.0, np.nan, 1.0])
    result = np.isnan(func(*[array] * n, alpha=alpha))
    if func == move_exp_nancorr:
        # Correlation of values that are all the same is undefined
        expected = np.array([True, True, True])
    else:
        expected = np.array([True, True, False])
    assert_allclose(result, expected)

    array = np.array([1.0, np.nan])
    result = np.isnan(func(*[array] * n, alpha=alpha))
    expected = np.array([True, True])
    assert_allclose(result, expected)

    array = np.array([0.1, np.nan])
    result = np.isnan(func(*[array] * n, alpha=alpha))
    expected = np.array([True, True])
    assert_allclose(result, expected)

    array = np.array([0.75, np.nan])
    result = np.isnan(func(*[array] * n, alpha=alpha))
    expected = np.array([True, True])
    assert_allclose(result, expected)

    array = np.array([0.5, np.nan])
    result = np.isnan(func(*[array] * n, alpha=alpha))
    expected = np.array([True, True])
    assert_allclose(result, expected)

    array = np.array([0.9, np.nan])
    result = np.isnan(func(*[array] * n, alpha=alpha))
    expected = np.array([True, True])
    assert_allclose(result, expected)

    array = np.array([0.95, np.nan, 1.0])
    result = np.isnan(func(*[array] * n, alpha=alpha))
    expected = np.array([True, True, False])
    assert_allclose(result, expected)

    array = np.array([0.59288027, np.nan, 0.4758262, 0.70877039])
    result = np.isnan(func(*[array] * n, alpha=alpha))
    expected = np.array([True, True, False, False])
    assert_allclose(result, expected)


def test_move_exp_nanmean_numeric():
    array = np.array([10, 0, np.nan, 10])

    result = move_exp_nanmean(array, alpha=0.5)
    expected = np.array([10.0, 3.3333333, 3.3333333, 8.1818182])
    assert_allclose(result, expected)

    result = move_exp_nanmean(array, alpha=0.25)
    expected = np.array([10.0, 4.2857143, 4.2857143, 7.1653543])
    assert_allclose(result, expected)


def test_move_exp_inf():
    array = np.array([np.inf])
    result = move_exp_nanmean(array, alpha=0.25)
    expected = np.array([np.inf])
    assert_allclose(result, expected)

    # `float16` isn't in `FloatArray`; numpy upcasts it to a supported gufunc loop at
    # runtime, so the calls below are fine but don't type-check.
    array = np.array([0, 0, np.inf], dtype=np.float16)
    result = move_exp_nanmean(array, alpha=1.0)  # type: ignore
    expected = np.array([0, 0, np.inf])
    assert_array_equal(result, expected)

    array = np.array([0, np.inf, np.inf], dtype=np.float16)
    result = move_exp_nanmean(array, alpha=1.0)  # type: ignore
    # Unclear if the final value should remain `inf` or become `nan` — it's changing to
    # `nan` because `alpha=1`, and so we get `inf * 0`...
    expected = np.array([0, np.inf, np.nan])
    assert_array_equal(result, expected)


def test_move_exp_nanmean_big():
    array = np.array(
        [[0.00000000e000, 1.19846209e308], [1.19846209e308, 1.19846209e308]]
    )
    result = move_exp_nanmean(array, alpha=1.0)
    expected = np.array(
        [[0.00000000e000, 1.19846209e308], [1.19846209e308, 1.19846209e308]]
    )
    assert_array_equal(result, expected)


def test_move_exp_nanmean_nan():
    array = np.array([[0, np.nan]])
    result = move_exp_nanmean(array, alpha=1.0)
    expected = np.array([[0, np.nan]])
    # Notably pandas returns [[0, 0]] here, which I think doesn't make sense — there's
    # no denominator remaining, since alpha is 1, so I think it should be `nan``
    assert_array_equal(result, expected)

    # Same here
    array = np.array([[1, np.nan]])
    result = move_exp_nanmean(array, alpha=1.0)
    expected = np.array([[1, np.nan]])
    assert_array_equal(result, expected)


@pytest.mark.xfail(
    reason="Decaying the numerator and denominator separately means we can overflow with sufficiently large values"
)
def test_move_exp_nanmean_big_x():
    array = np.array(
        [[0.00000000e000, 1.19846209e308], [1.19846209e308, 1.19846209e308]]
    )
    result = move_exp_nanmean(array, alpha=0.5)
    expected = np.array(
        [[0.00000000e000, 7.989747e307], [1.19846209e308, 1.19846209e308]]
    )
    assert_array_equal(result, expected)


@pytest.mark.parametrize("shape", [(3, 500)], indirect=True)
def test_move_exp_endian(array):
    expected = move_exp_nanmean(array, alpha=0.25)

    array = array.astype(array.dtype.newbyteorder(">"))
    result = move_exp_nanmean(array, alpha=0.25)

    assert_allclose(result, expected)


def test_move_exp_nansum_numeric():
    array = np.array([10, 0, np.nan, 10])

    result = move_exp_nansum(array, alpha=0.5)
    expected = np.array([10.0, 5.0, 2.5, 11.25])
    assert_allclose(result, expected)

    result = move_exp_nansum(array, alpha=0.25)
    expected = np.array([10.0, 7.5, 5.625, 14.21875])
    assert_allclose(result, expected)


def test_move_exp_nancorr_numeric():
    array1 = np.array([10, 0, 5, 10])
    array2 = np.array([10, 0, 10, 5])

    result = move_exp_nancorr(array1, array2, alpha=0.5)
    expected = np.array([np.nan, 1.0, 0.8485281, 0.2274294])
    assert_allclose(result, expected)

    result = move_exp_nancorr(array1, array2, alpha=0.25)
    expected = np.array([np.nan, 1.0, 0.85, 0.4789468])
    assert_allclose(result, expected)


@pytest.mark.parametrize(
    "func",
    MOVE_EXP_FUNCS,
)
@pytest.mark.parametrize("alpha", [0.5, 0.1])
@pytest.mark.parametrize("shape", [(3, 500)], indirect=True)
def test_move_exp_alphas(array, alpha: float, func):
    c = COMPARISONS[func]

    # Supply alphas as a 1D array
    alphas = np.full(array.shape[-1], alpha)

    result = c["numbagg"](array, alpha=alphas)()
    expected = c["numbagg"](array, alpha=alpha)()
    assert_allclose(result, expected)

    result = c["numbagg"](array.T, alpha=alphas)(axis=0).T
    assert_allclose(result, expected)

    result = c["numbagg"](array.T, alpha=alpha)(axis=0).T
    assert_allclose(result, expected)


@pytest.mark.parametrize("func", MOVE_EXP_FUNCS)
@pytest.mark.parametrize("axis", [-1, 0])
def test_move_exp_0d_array_alpha(func, axis):
    # A 0-d array is a scalar, as it is to numpy and to `nanquantile`'s
    # `quantiles`, so it should behave exactly like the Python float it holds.
    # Previously it took the full-array branch and failed with a gufunc
    # "does not have enough dimensions" error.
    c = COMPARISONS[func]
    array = np.random.RandomState(0).rand(3, 20)

    expected = c["numbagg"](array, alpha=0.5)(axis=axis)
    result = c["numbagg"](array, alpha=np.array(0.5))(axis=axis)
    assert_allclose(result, expected)


def test_move_exp_axis_tuple():
    # Tuple axis should be unpacked to a single int and produce the same
    # result as the equivalent integer axis.
    array = np.array([1.0, 2.0, 3.0, 4.0])
    expected = move_exp_nansum(array, alpha=0.5, axis=0)

    result = move_exp_nansum(array, alpha=0.5, axis=(0,))
    assert_allclose(result, expected)

    # Same with an array alpha — the alpha-broadcasting branch must run after
    # the axis tuple is unpacked.
    alphas = np.full(array.shape[-1], 0.5)
    result = move_exp_nansum(array, alpha=alphas, axis=(0,))
    assert_allclose(result, expected)


@pytest.mark.parametrize(
    "axis",
    [np.int64(0), np.array(0), [0], range(1), np.array([0])],
    ids=["np-integer", "0d-array", "list", "range", "1d-array"],
)
def test_move_exp_axis_spellings(axis):
    # As in `test_move_axis_spellings`: every spelling numpy accepts for a single
    # axis, including the list dask passes.
    array = np.arange(12.0).reshape(3, 4)

    assert_allclose(
        move_exp_nansum(array, alpha=0.5, axis=axis),
        move_exp_nansum(array, alpha=0.5, axis=0),
    )


@pytest.mark.parametrize("axis", [(), [], range(0)])
def test_move_exp_axis_empty(axis):
    # An empty axis means no reduction — return the input unchanged.
    array = np.array([1.0, 2.0, 3.0, 4.0])
    result = move_exp_nansum(array, alpha=0.5, axis=axis)
    assert_array_equal(result, array)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("func", MOVE_EXP_FUNCS, ids=lambda func: func.__name__)
def test_move_exp_dtype_preservation(func, dtype):
    # A scalar `alpha` is broadcast into an array before it reaches the gufunc, and
    # that array is a real operand for loop selection: while it was float64 it
    # selected the float64 loop and every function here returned float64 for
    # float32 input, unlike the windowed functions.
    array = np.random.default_rng(0).standard_normal(20).astype(dtype)
    n = n_data_arrays(func)

    assert func(*[array] * n, alpha=0.2).dtype == dtype


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("func", MOVE_EXP_FUNCS, ids=lambda func: func.__name__)
def test_move_exp_dtype_is_set_by_the_data_not_the_decay_parameters(func, dtype):
    # The docstring presents a scalar `alpha` and a per-observation `alpha` as the
    # same operation, so they must agree on the output dtype. `np.full`, `np.linspace`
    # and `np.float64(...)` all produce float64, and each is an operand for loop
    # selection, so without the cast in `ndmoveexp.__call__` these return float64 for
    # float32 input while the scalar form returns float32.
    # 2-D data so that `alpha_nd` is genuinely ND: with 1-D data it would be
    # identical to `alpha_1d` and the per-element `alpha` path would go untested.
    array = np.random.default_rng(0).standard_normal((4, 20)).astype(dtype)
    args = [array] * n_data_arrays(func)
    alpha_1d = np.full(20, 0.2)
    alpha_nd = np.full(array.shape, 0.2)

    assert func(*args, alpha=alpha_1d).dtype == dtype
    assert func(*args, alpha=alpha_nd).dtype == dtype
    assert func(*args, alpha=0.2, min_weight=np.float64(0.5)).dtype == dtype
    assert func(*args, alpha=alpha_1d.astype(np.float32)).dtype == dtype


def _exact_exp_moments(a1, a2, alpha):
    """Final `var`, `cov` & `corr` of `move_exp_*`, computed with exact arithmetic."""
    decay = 1 - Fraction(alpha)
    x1 = [Fraction(float(x)) for x in a1]
    x2 = [Fraction(float(x)) for x in a2]
    weights = [decay**i for i in reversed(range(len(x1)))]

    total = sum(weights)
    mean1 = sum(w * x for w, x in zip(weights, x1)) / total
    mean2 = sum(w * x for w, x in zip(weights, x2)) / total
    var1 = sum(w * (x - mean1) ** 2 for w, x in zip(weights, x1)) / total
    var2 = sum(w * (x - mean2) ** 2 for w, x in zip(weights, x2)) / total
    cov = sum(w * (x - mean1) * (y - mean2) for w, x, y in zip(weights, x1, x2)) / total
    bias = 1 - sum(w**2 for w in weights) / total**2

    return float(var1 / bias), float(cov / bias), float(cov) / float(var1 * var2) ** 0.5


@pytest.mark.parametrize(
    ("offset", "dtype"),
    [(0.0, np.float64), (1.75e9, np.float64), (1e4, np.float32)],
)
@pytest.mark.parametrize("case", ["constant offset", "outlier first", "level change"])
def test_move_exp_moments_vs_exact_reference(offset, dtype, case):
    rng = np.random.default_rng(0)
    a1 = rng.standard_normal(60) + offset
    a2 = 0.5 * a1 + rng.standard_normal(60)
    if case == "outlier first":
        a1[0] += 1e6
    elif case == "level change":
        a1[:20] -= 1e4
    a1, a2 = a1.astype(dtype), a2.astype(dtype)

    var, cov, corr = _exact_exp_moments(a1, a2, alpha=0.25)

    assert_allclose(move_exp_nanvar(a1, alpha=0.25)[-1], var, rtol=1e-5)
    assert_allclose(move_exp_nanstd(a1, alpha=0.25)[-1], var**0.5, rtol=1e-5)
    assert_allclose(move_exp_nancov(a1, a2, alpha=0.25)[-1], cov, rtol=1e-5)
    assert_allclose(move_exp_nancorr(a1, a2, alpha=0.25)[-1], corr, rtol=1e-5)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("alpha", [0.01, 0.5, 0.99])
def test_move_exp_moments_stay_in_range(alpha, dtype):
    rng = np.random.default_rng(0)
    offsets = np.array([0.0, 1e4, 1e8, 1e9])[:, None]
    a1 = (rng.standard_normal((4, 1000)) + offsets).astype(dtype)
    a2 = (rng.standard_normal((4, 1000)) + offsets).astype(dtype)

    assert (move_exp_nanvar(a1, alpha=alpha)[:, 1:] >= 0).all()
    assert (move_exp_nanstd(a1, alpha=alpha)[:, 1:] >= 0).all()
    corr = move_exp_nancorr(a1, a2, alpha=alpha)
    assert np.nanmax(np.abs(corr)) <= 1 + 1e-12


def test_move_exp_nanvar_constant_is_zero():
    assert_array_equal(move_exp_nanvar(np.full(50, 1e8 + 0.1), alpha=0.1)[1:], 0.0)


def test_move_exp_moments_inf():
    a1 = np.array([1.0, 2.0, np.inf, 3.0, 4.0])
    a2 = np.array([1.0, 3.0, 2.0, 5.0, 4.0])

    for result in [
        move_exp_nanvar(a1, alpha=0.5),
        move_exp_nanstd(a1, alpha=0.5),
        move_exp_nancov(a1, a2, alpha=0.5),
        move_exp_nancorr(a1, a2, alpha=0.5),
    ]:
        assert_array_equal(np.isnan(result), [True, False, True, True, True])


@pytest.mark.filterwarnings("ignore:overflow encountered")
@pytest.mark.parametrize("scales", [(1e160, 1.0), (1.0, 1e160), (1e160, 1e160)])
def test_move_exp_moments_overflow(scales):
    # Squaring these values overflows, which should give NaN rather than a finite value.
    rng = np.random.default_rng(1)
    a1 = rng.standard_normal(50) * scales[0]
    a2 = rng.standard_normal(50) * scales[1]

    assert np.isnan(move_exp_nancorr(a1, a2, alpha=0.2)[-1])
    largest = max((a1, a2), key=lambda a: np.abs(a).max())
    assert np.isnan(move_exp_nanvar(largest, alpha=0.2)[-1])
    assert np.isnan(move_exp_nanstd(largest, alpha=0.2)[-1])
