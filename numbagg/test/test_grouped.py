import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_almost_equal, assert_array_equal

from numbagg import GROUPED_FUNCS
from numbagg.grouped import (
    group_nanall,
    group_nanany,
    group_nanargmax,
    group_nanargmin,
    group_nancount,
    group_nanfirst,
    group_nanlast,
    group_nanmax,
    group_nanmean,
    group_nanmin,
    group_nanprod,
    group_nanstd,
    group_nansum,
    group_nansum_of_squares,
    group_nanvar,
)
from numbagg.test.conftest import COMPARISONS


def pandas_idxmax(grouped):
    """
    `SeriesGroupBy.idxmax` equivalent which returns -1 for all-NA groups, as numbagg's
    `group_nanargmax` does. pandas raises `ValueError` on such a group, so we only
    call `idxmax` on groups which have a valid value.
    """
    return grouped.agg(lambda x: x.idxmax() if x.notna().any() else -1)


def pandas_idxmin(grouped):
    """As `pandas_idxmax`, for `group_nanargmin`."""
    return grouped.agg(lambda x: x.idxmin() if x.notna().any() else -1)


FUNCTIONS = [
    (group_nanall, lambda x: x.all(), None),
    (group_nanany, lambda x: x.any(), None),
    (group_nanargmax, pandas_idxmax, np.nanargmax),
    (group_nanargmin, pandas_idxmin, np.nanargmin),
    (group_nancount, lambda x: x.count(), None),
    (group_nanfirst, lambda x: x.first(), None),
    (group_nanlast, lambda x: x.last(), None),
    (group_nanmax, lambda x: x.max(), np.nanmax),
    (group_nanmean, lambda x: x.mean(), np.nanmean),
    (group_nanmin, lambda x: x.min(), np.nanmin),
    (group_nanprod, lambda x: x.prod(), np.nanprod),
    (group_nanstd, lambda x: x.std(), np.nanstd),
    (group_nansum, lambda x: x.sum(), np.nansum),
    (group_nanvar, lambda x: x.var(), np.nanvar),
    (
        group_nansum_of_squares,
        lambda x: x.agg(lambda y: (y**2).sum()),
        lambda x: np.nansum(x**2),
    ),
]

# Functions which return the same scalar if one is passed
FUNCTIONS_CONSTANT = [
    fs
    for fs in FUNCTIONS
    if fs[0]
    in {
        group_nanmean,
        group_nansum,
        group_nanfirst,
        group_nanlast,
        group_nanprod,
        group_nanmin,
        group_nanmax,
    }
]


@pytest.fixture(params=[np.float64, np.int32, np.int64, np.bool_], scope="module")
def dtype(request):
    return request.param


@pytest.fixture(scope="module")
def labels(rs):
    # `-1` is a special value for missing labels
    labels = rs.choice([-1, 0, 1, 2, 3, 4], size=200)
    # The tests are dependent on this being dense
    assert len(np.unique(labels)) == 6
    return labels


@pytest.fixture(scope="module")
def values(rs, labels, dtype):
    if dtype in (np.int32, np.int64):
        # `randint` returns the platform's default integer — `int64` on 64-bit Linux —
        # so the cast is what makes this fixture deliver the parametrized width.
        return rs.randint(-100, 100, size=200).astype(dtype)
    elif dtype == np.float64:
        vals = rs.rand(200)
        vals = np.where(vals > 0.1, vals, np.nan)
        # Have one group all missing
        return np.where(labels != 2, vals, np.nan)
    elif dtype == np.bool_:
        return rs.choice([True, False], size=200)
    else:
        raise ValueError(f"dtype {dtype} not supported")


def test_values_fixture_dtype(values, dtype):
    """The `values` fixture delivers the dtype it is parametrized with.

    `np.random.RandomState.randint` returns the platform's default integer rather than
    a fixed width, so the `int32` parametrization silently ran against `int64` on
    64-bit Linux and the `int32` kernels went untested by everything using this fixture.
    """
    assert values.dtype == dtype


@pytest.mark.parametrize("numbagg_func, pandas_func, numpy_func", FUNCTIONS)
def test_group_pandas_comparison(
    values, labels, numbagg_func, pandas_func, numpy_func, dtype
):
    """
    Old test approach, directly parametrizing over functions. Can be removed once we're
    confident the new approach covers everything.
    """
    # Pandas uses `NaN` rather than `-1` for missing labels
    pandas_labels = np.where(labels >= 0, labels, np.nan)
    expected = pandas_func(pd.Series(values).groupby(pandas_labels))
    if dtype in [np.int32, np.int64]:
        if not numbagg_func.supports_ints:
            pytest.skip(f"{numbagg_func} doesn't support ints")
        if numbagg_func == group_nanprod:
            pytest.skip("group_nanprod result too large")
    elif dtype == np.bool_:
        if not numbagg_func.supports_bool:
            pytest.skip(f"{numbagg_func} doesn't support bools")

    result = numbagg_func(values, labels)
    if dtype != np.bool_ and numpy_func is not None:
        # numpy's dtype for the same reduction, such as int32 for the maximum of int32
        # values and int64 for their sum.
        assert result.dtype == np.asarray(numpy_func(values)).dtype
    assert_almost_equal(result, expected.values)


@pytest.mark.parametrize(
    "func",
    GROUPED_FUNCS,
)
@pytest.mark.parametrize("shape", [(1, 500)], indirect=True)
def test_group_pandas_comp(array, func):
    """
    New test approach, using `COMPARISONS`
    """
    c = COMPARISONS[func]

    result = c["numbagg"](array)()
    expected_pandas = c["pandas"](array)().values

    assert_allclose(result, expected_pandas)


@pytest.mark.parametrize(
    "func",
    [f for f in GROUPED_FUNCS if f.supports_ddof],
)
@pytest.mark.parametrize("shape", [(1, 500)], indirect=True)
@pytest.mark.parametrize("ddof", [0, 1, 5])
def test_group_pandas_comp_ddof(array, func, ddof):
    c = COMPARISONS[func]

    result = c["numbagg"](array, ddof=ddof)()
    expected_pandas = c["pandas"](array, ddof=ddof)().values

    assert_allclose(result, expected_pandas)


@pytest.mark.parametrize("numbagg_func, pandas_func, _", FUNCTIONS)
def test_all_nan_for_label(numbagg_func, pandas_func, _):
    values = np.array([1.0, 2.0, np.nan, np.nan])
    group = np.array([0, 0, 1, 1])
    expected = pandas_func(pd.Series(values).groupby(group))
    result = numbagg_func(values, group)
    assert_almost_equal(result, expected.values)


@pytest.mark.parametrize("numbagg_func, pandas_func, _", FUNCTIONS)
def test_no_valid_labels(numbagg_func, pandas_func, _):
    values = np.array([1.0, 2.0, 3.0, 4.0])
    group = np.array([-1, -1, -1, -1])

    # Replace -1 with nan for pandas group
    pandas_group = group.copy().astype(float)
    pandas_group[pandas_group == -1] = np.nan

    expected = pandas_func(pd.Series(values).groupby(pandas_group))
    result = numbagg_func(values, group)
    assert_almost_equal(result, expected.values)


@pytest.mark.parametrize("numbagg_func, pandas_func, _", FUNCTIONS)
def test_single_nan_for_label(numbagg_func, pandas_func, _):
    values = np.array([1.0, 2.0, np.nan])
    group = np.array([0, 0, 1])
    expected = pandas_func(pd.Series(values).groupby(group))
    result = numbagg_func(values, group)
    assert_almost_equal(result, expected.values)


@pytest.mark.parametrize("numbagg_func, pandas_func, _", FUNCTIONS)
def test_all_values_are_nan(numbagg_func, pandas_func, _):
    values = np.array([np.nan, np.nan, np.nan])
    group = np.array([0, 1, 2])
    expected = pandas_func(pd.Series(values).groupby(group))
    result = numbagg_func(values, group)
    assert_almost_equal(result, expected.values)


def groupby_mean_pandas(values, group):
    # like pd.Series(values).groupby(group).mean()
    labels, uniques = pd.factorize(group, sort=True)
    result = group_nanmean(values, labels, num_labels=len(uniques))
    return pd.Series(result, index=uniques)


@pytest.mark.parametrize(
    "dtype", [np.float32, np.float64, np.bool_, np.int32, np.int64], indirect=True
)
def test_groupby_mean_types(dtype):
    rs = np.random.RandomState(0)
    if dtype == np.bool_:
        values = rs.choice([True, False], size=2000)
    elif np.issubdtype(dtype, np.integer):
        # `rand` returns values in `[0, 1)`, which truncate to all-zero on the
        # way to an integer dtype.
        values = rs.randint(-100, 100, size=2000).astype(dtype)
    else:
        values = rs.rand(2000).astype(dtype)
    assert values.dtype == dtype
    # Guard against the values degenerating to a single repeated value: every
    # group's mean would then be that value, and the comparison below would
    # hold whatever the kernel returned.
    assert len(np.unique(values)) > 1
    group = rs.choice([np.nan, 1, 2, 3, 4, 5], size=values.shape)
    expected = pd.Series(values).groupby(group).mean()
    result = groupby_mean_pandas(values, group)
    assert_almost_equal(result, expected.values)


@pytest.mark.parametrize(
    "numbagg_func, pandas_func, exp",
    [
        (group_nansum, lambda x: x.sum(), 0),
        (group_nanprod, lambda x: x.prod(), 1),
        (group_nanargmin, pandas_idxmin, -1),
    ],
)
def test_groupby_empty_numeric_operations(numbagg_func, pandas_func, exp):
    values = np.array([np.nan, np.nan, np.nan])
    group = np.array([0, 1, 2])
    expected_array = np.array([exp] * len(values))
    expected = pandas_func(pd.Series(values).groupby(group))

    result = numbagg_func(values, group)

    np.testing.assert_equal(result, expected_array)
    assert_almost_equal(result, expected.values)


@pytest.mark.parametrize("func", [f[0] for f in FUNCTIONS])
def test_additional_dim_equivalence(func, values, labels, dtype):
    if dtype == np.bool_ and not func.supports_bool:
        pytest.skip(f"{func} doesn't support bools")
    if dtype in [np.int32, np.int64]:
        if not func.supports_ints:
            pytest.skip(f"{func} doesn't support ints")
    values = values[:10]
    labels = labels[:10]
    expected = func(values, labels)
    values_2d = np.tile(values[:10], (2, 1))
    result = func(values_2d, labels, axis=1)[0]
    assert_almost_equal(result, expected)


@pytest.mark.parametrize("labels_type", [np.int8, np.int16, np.int32, np.int64])
@pytest.mark.parametrize("func, _, npfunc", [f for f in FUNCTIONS_CONSTANT])
def test_group_func_axis_1d_labels(func, _, npfunc, labels_type):
    if npfunc is None:
        pytest.skip("No numpy equivalent")

    values = np.arange(5.0)
    labels = np.arange(5, dtype=labels_type)
    result = func(values, labels)
    assert_almost_equal(result, values)

    values2d = np.arange(25.0).reshape(5, 5)

    with pytest.raises(ValueError) as excinfo:
        result = func(values2d, labels)
    assert "axis required" in str(excinfo.value)

    result = func(values2d, labels, axis=1)
    assert_almost_equal(result, values2d)

    result = func(values2d, labels, axis=(1,))
    assert_almost_equal(result, values2d)

    result = func(values2d, labels, axis=np.int64(1))
    assert_almost_equal(result, values2d)

    result = func(values2d, labels, axis=[1])
    assert_almost_equal(result, values2d)

    result = func(values2d, labels, axis=0)
    assert_almost_equal(result, values2d.T)

    with pytest.raises(ValueError) as excinfo:
        func(values2d, labels[:4], axis=0)
    assert "must have same shape" in str(excinfo.value)

    with pytest.raises(ValueError) as excinfo:
        func(values2d, labels[:4], axis=(0,))
    assert "must have same shape" in str(excinfo.value)

    result = func(values2d, [0, 0, -1, 1, 1], axis=1)
    expected = np.stack(
        [npfunc(values2d[:, :2], axis=1), npfunc(values2d[:, 3:], axis=1)], axis=-1
    )
    assert_almost_equal(result, expected)


@pytest.mark.parametrize("func", [f[0] for f in FUNCTIONS_CONSTANT])
def test_group_axis_2d_labels(func):
    values = np.arange(25.0).reshape(5, 5)
    labels = np.arange(25).reshape(5, 5)
    result = func(values, labels)
    assert_almost_equal(result, values.ravel())

    values3d = np.arange(125.0).reshape(5, 5, 5)
    result = func(values3d, labels, axis=(1, 2))
    assert_almost_equal(result, values3d.reshape(5, -1))


@pytest.mark.parametrize("func", [f[0] for f in FUNCTIONS])
def test_group_nd_labels_all_functions(func):
    """Test all grouped functions with N-dimensional labels.

    This verifies that all functions correctly iterate using np.ndindex
    rather than range(len(values)), which only works for 1D.

    The test compares results from:
    - 2D values/labels with axis=None
    - Equivalent flattened 1D values/labels

    These should produce identical results since axis=None treats the
    array as flat anyway.
    """
    # 2D case: axis=None with matching shapes
    values_2d = np.array([[1.0, 5.0, 3.0], [2.0, 4.0, 6.0]])
    labels_2d = np.array([[0, 0, 1], [1, 2, 2]])

    # Equivalent 1D case
    values_1d = values_2d.ravel()
    labels_1d = labels_2d.ravel()

    # Both should give the same result
    result_2d = func(values_2d, labels_2d)
    result_1d = func(values_1d, labels_1d)

    assert_allclose(result_2d, result_1d)

    # Also test axis=tuple case: (batch, spatial_dim1, spatial_dim2)
    values_3d = np.arange(24.0).reshape(2, 3, 4)
    labels_spatial = np.arange(12).reshape(3, 4)  # Each element is its own group

    result_tuple = func(values_3d, labels_spatial, axis=(1, 2))
    assert result_tuple.shape == (2, 12)

    # Compare with flattened: should match applying func to each batch separately
    for batch in range(2):
        result_1d_batch = func(values_3d[batch].ravel(), labels_spatial.ravel())
        assert_allclose(result_tuple[batch], result_1d_batch)


def test_numeric_int_nancount():
    values = np.array([1, 2, 3, 4, 5], dtype=np.int32)
    labels = np.array([0, 0, 0, 1, 1], dtype=np.int32)

    result = group_nancount(values, labels)
    assert_almost_equal(result, np.array([3, 2]))


@pytest.mark.parametrize(
    "dtype", ["?", "i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", "f4", "f8"]
)
def test_counts_sums_and_positions_past_the_values_dtype(dtype):
    """A group with more values than a small integer dtype holds, and a value whose
    square it can't hold."""
    n = 70_000
    values = np.ones(n, dtype)
    values[n - 20] = 0
    if dtype != "?":
        values[n - 10] = 16
    # Group 0 has all but the last five values, group 1 those five, and group 2 none.
    labels = np.zeros(n, np.int64)
    labels[-5:] = 1
    groups = [values[:-5], values[-5:], values[:0]]

    def positions(numpy_func):
        return np.array([numpy_func(groups[0]), n - 5 + numpy_func(groups[1]), -1])

    expected = {
        group_nancount: np.array([n - 5, 5, 0], np.int64),
        group_nansum: np.array([np.sum(group) for group in groups]),
        group_nansum_of_squares: np.array(
            [np.sum(group.astype(np.sum(group).dtype) ** 2) for group in groups]
        ),
        group_nanargmax: positions(np.argmax),
        group_nanargmin: positions(np.argmin),
    }
    for func, exp in expected.items():
        result = func(values, labels, num_labels=3)
        assert result.dtype == exp.dtype, repr(func)
        assert_array_equal(result, exp, err_msg=repr(func))


@pytest.mark.parametrize(
    "dtype", ["?", "i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", "f4", "f8"]
)
@pytest.mark.parametrize(
    "func", [group_nanfirst, group_nanlast, group_nanmin, group_nanmax]
)
def test_empty_group_value(func, dtype):
    """A group with no values gets NaN for floats, and the lowest value of the
    dtype for integers and bools, which have no NaN."""
    values = np.array([1, 0, 1, 1], dtype)
    labels = np.array([0, 0, 2, 2])

    result = func(values, labels)

    assert result.dtype == dtype
    if dtype.startswith("f"):
        empty = np.nan
    elif dtype == "?":
        empty = False
    else:
        empty = np.iinfo(dtype).min
    assert_array_equal(result[1], empty)
    # The other groups are unaffected.
    assert_array_equal(result[[0, 2]], [func(values[:2], labels[:2])[0], 1])


@pytest.mark.parametrize(
    "func, numpy_func",
    [
        (group_nanmin, np.min),
        (group_nanmax, np.max),
        (group_nanfirst, lambda x: x[0]),
        (group_nanlast, lambda x: x[-1]),
    ],
)
def test_bool_keeps_dtype(func, numpy_func):
    """Bool input gives a bool result, as `np.min` and `np.max` do on a bool array,
    and a group with no values gets `False`, bool's lowest value."""
    values = np.array([True, False, True, True, False, False, True])
    labels = np.array([0, 0, 2, 2, 3, 3, 4])

    result = func(values, labels)

    expected = np.array([numpy_func(values[labels == label]) for label in [0, 2, 3, 4]])
    assert result.dtype == np.bool_
    assert expected.dtype == np.bool_
    assert_array_equal(result[[0, 2, 3, 4]], expected)
    assert_array_equal(result[1], False)


def test_numeric_int_nanmean():
    values = np.array([1, 2, 3, 4, 5, 6], dtype=np.int32)
    labels = np.array([0, 0, 0, 1, 1, 2], dtype=np.int32)

    result = group_nanmean(values, labels)
    assert_almost_equal(result, np.array([2.0, 4.5, 6.0]))


def test_numeric_int_nanmin():
    values = np.array([1, 2, 3, 4, 5, 6], dtype=np.int32)
    labels = np.array([0, 0, 0, 1, 1, 2], dtype=np.int32)

    result = group_nanmin(values, labels)
    assert_almost_equal(result, np.array([1, 4, 6]))


def test_numeric_int_nanprod():
    values = np.array([1, 2, 3, 4, 5, 6], dtype=np.int32)
    labels = np.array([0, 0, 0, 1, 1, 2], dtype=np.int32)

    result = group_nanprod(values, labels)
    assert_almost_equal(result, np.array([6, 20, 6]))

    values = np.array([1, 2, -3, 4, 5, 6], dtype=np.int32)
    labels = np.array([0, 0, 0, 1, 1, 2], dtype=np.int32)

    result = group_nanprod(values, labels)
    assert_almost_equal(result, np.array([-6, 20, 6]))


@pytest.mark.parametrize("labels_dtype", [np.int8, np.int16, np.int32, np.int64])
@pytest.mark.parametrize("func", [group_nanmean, group_nansum])
@pytest.mark.parametrize("n", [127, 128, 255, 256, 1000])
def test_int8(n, func, labels_dtype):
    data = np.random.randn(n)
    assert_almost_equal(
        getattr(np, func.__name__.removeprefix("group_nan"))(data),
        func(data, np.zeros((n,), dtype=labels_dtype))[0],
    )


@pytest.mark.parametrize("labels_dtype", [np.int8, np.int16, np.int32, np.int64])
@pytest.mark.parametrize("func", [group_nanmean, group_nansum])
def test_int8_again(labels_dtype, func):
    array = np.array(
        [
            [0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
            [2, 2, 2, 2, 2, 3, 3, 3, 3, 3],
            [4, 4, 4, 4, 4, 5, 5, 5, 5, 5],
            [6, 6, 6, 6, 6, 7, 7, 7, 7, 7],
            [8, 8, 8, 8, 8, 9, 9, 9, 9, 10],
        ],
    )
    by = np.array([0, 0, 0, 1, 1, 2, 2, 3, 3, 3], dtype=labels_dtype)

    expected = getattr(
        pd.DataFrame(array.T).groupby(by), func.__name__.removeprefix("group_nan")
    )().T
    # https://github.com/numbagg/numbagg/issues/213
    result = func(array, by, axis=-1)
    if func.supports_ints:
        # The result takes the dtype of the values, not of the labels.
        assert result.dtype == array.dtype
    assert_almost_equal(result, expected)
    # Amazingly it can also be more incorrect with another run!
    assert_almost_equal(func(array, by, axis=-1), expected)


@pytest.mark.parametrize("dtype", [np.int8, np.int16])
@pytest.mark.parametrize("func", [group_nansum, group_nanmean])
def test_negative_labels_with_narrow_label_dtype(dtype, func):
    """
    Negative labels are skipped when there are more values than the labels dtype holds.
    """
    n = int(np.iinfo(dtype).max) + 1
    values = np.ones(n)
    labels = np.zeros(n, dtype=dtype)
    labels[n // 2 :] = -1

    result = func(values, labels)

    # Half the values are in label 0; the rest are dropped as unlabelled.
    expected = np.array([n // 2 if func is group_nansum else 1.0])
    assert_almost_equal(result, expected)
    # The label dtype shouldn't change the answer.
    assert_almost_equal(result, func(values, labels.astype(np.int64)))


@pytest.mark.parametrize("dtype", [np.int8, np.int16])
@pytest.mark.parametrize("func", [group_nansum, group_nanmean])
def test_max_label_with_narrow_label_dtype(dtype, func):
    """
    A label at the labels dtype's maximum doesn't overflow the `num_labels` add.
    """
    max_label = int(np.iinfo(dtype).max)
    values = np.ones(10)
    labels = np.full(10, max_label, dtype=dtype)

    result = func(values, labels)

    assert result.shape == (max_label + 1,)
    assert_almost_equal(result[-1], 10.0 if func is group_nansum else 1.0)
    # The label dtype shouldn't change the answer.
    assert_almost_equal(result, func(values, labels.astype(np.int64)))


def test_dimensionality():
    func = group_nansum

    values = np.arange(6)
    labels = np.arange(6)

    result = func(values, labels)
    assert result.shape == (6,)

    result = func(values, labels, axis=-1)
    assert result.shape == (6,)

    result = func(values.reshape(1, 6), labels, axis=-1)
    assert result.shape == (1, 6)

    with pytest.raises(ValueError):
        func(values.reshape(1, 6), labels)

    values2 = np.arange(24).reshape(6, 4)
    labels2 = np.arange(4)

    result = func(values2, labels2, axis=-1)
    assert result.shape == (6, 4)

    result = func(values2.reshape(1, 6, 4), labels2, axis=-1)
    assert result.shape == (1, 6, 4)

    result = func(values2.reshape(1, 6, 2, 2), labels2.reshape(2, 2), axis=(-1, -2))
    assert result.shape == (1, 6, 4)

    with pytest.raises(ValueError):
        func(values2, labels)


def test_argmax_argmin_axis_tuple():
    """Test group_nanargmax/argmin with axis=tuple (multi-dimensional groupby).

    This is the xarray use case: groupby multiple dimensions simultaneously.
    E.g., (time, lat, lon) grouped by 2D (lat, lon) region labels.
    """
    # Shape: (2, 3, 4) - like (time, lat, lon)
    values = np.arange(24.0).reshape(2, 3, 4)
    # 2D labels for (lat, lon) - each spatial point belongs to a group
    labels = np.array([[0, 0, 1, 1], [0, 1, 1, 2], [2, 2, 2, 2]])

    # Group by last two dimensions
    result = group_nanargmax(values, labels, axis=(1, 2))

    # For each time slice, find argmax within each label group
    # Result shape: (2, 3) - (time, num_groups)
    assert result.shape == (2, 3)

    # Verify: for time=0, the values are 0-11 reshaped to (3,4)
    # Label 0: positions (0,0), (0,1), (1,0) -> values 0, 1, 4 -> max at flat index 4
    # Label 1: positions (0,2), (0,3), (1,1), (1,2) -> values 2, 3, 5, 6 -> max at flat index 6
    # Label 2: positions (1,3), (2,0), (2,1), (2,2), (2,3) -> values 7, 8, 9, 10, 11 -> max at flat index 11
    expected_t0 = np.array([4.0, 6.0, 11.0])
    assert_allclose(result[0], expected_t0)

    # Test argmin too
    result_min = group_nanargmin(values, labels, axis=(1, 2))
    assert result_min.shape == (2, 3)
    # Label 0: min at flat index 0, Label 1: min at flat index 2, Label 2: min at flat index 7
    expected_min_t0 = np.array([0.0, 2.0, 7.0])
    assert_allclose(result_min[0], expected_min_t0)


def test_argmax_argmin_2d_axis_none():
    """Test group_nanargmax/argmin with 2D arrays and axis=None.

    When axis=None and both values and labels have the same N-dimensional shape,
    the function should return flattened indices (matching numpy's argmax behavior).
    """
    values = np.array([[1.0, 5.0, 3.0], [2.0, 4.0, 6.0]])
    labels = np.array([[0, 0, 1], [1, 2, 2]])

    # Test group_nanargmax
    result = group_nanargmax(values, labels)

    # Flattened values: [1.0, 5.0, 3.0, 2.0, 4.0, 6.0]
    # Flattened labels: [0, 0, 1, 1, 2, 2]
    # Label 0: flat indices 0,1 -> values 1.0, 5.0 -> max at flat index 1
    # Label 1: flat indices 2,3 -> values 3.0, 2.0 -> max at flat index 2
    # Label 2: flat indices 4,5 -> values 4.0, 6.0 -> max at flat index 5
    expected_argmax = np.array([1.0, 2.0, 5.0])
    assert_allclose(result, expected_argmax)

    # Verify with np.unravel_index
    for label in range(3):
        flat_idx = int(result[label])
        coords = np.unravel_index(flat_idx, values.shape)
        flat_labels = labels.ravel()
        flat_values = values.ravel()
        label_mask = flat_labels == label
        expected_max = flat_values[label_mask].max()
        assert values[coords] == expected_max

    # Test group_nanargmin
    result = group_nanargmin(values, labels)

    # Label 0: flat indices 0,1 -> values 1.0, 5.0 -> min at flat index 0
    # Label 1: flat indices 2,3 -> values 3.0, 2.0 -> min at flat index 3
    # Label 2: flat indices 4,5 -> values 4.0, 6.0 -> min at flat index 4
    expected_argmin = np.array([0.0, 3.0, 4.0])
    assert_allclose(result, expected_argmin)

    # Verify with np.unravel_index
    for label in range(3):
        flat_idx = int(result[label])
        coords = np.unravel_index(flat_idx, values.shape)
        flat_labels = labels.ravel()
        flat_values = values.ravel()
        label_mask = flat_labels == label
        expected_min = flat_values[label_mask].min()
        assert values[coords] == expected_min


@pytest.mark.parametrize(
    "func",
    [f for f in GROUPED_FUNCS if not f.supports_bool],
)
def test_bool_input_with_supports_bool_false(func):
    """Test that bool input to functions with supports_bool=False raises TypeError."""
    values = np.array([True, False, True, True, False], dtype=np.bool_)
    labels = np.array([0, 0, 1, 1, 1], dtype=np.int64)

    with pytest.raises(TypeError, match="does not support boolean input"):
        func(values, labels, num_labels=2)


def test_group_nanmean_bool():
    """Regression test for #131: group_nanmean with bool input."""
    values = np.array([True, True, False])
    labels = np.array([0, 0, 0])
    result = group_nanmean(values, labels)
    expected = np.array([2 / 3])
    assert_almost_equal(result, expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("ddof", [0, 1])
@pytest.mark.parametrize(
    "func, np_func", [(group_nanvar, np.nanvar), (group_nanstd, np.nanstd)]
)
def test_group_var_std_large_offset(func, np_func, dtype, ddof):
    # A large common offset makes the one-pass `E[x^2] - E[x]^2` formula cancel
    # catastrophically: float64 returned 0 and float32 a negative variance.
    offset = 1e9 if dtype == np.float64 else 1e4
    values = (offset + np.array([1, 2, 3, np.nan, 4, 6, 8])).astype(dtype)
    labels = np.array([0, 0, 0, 0, 1, 1, 1])
    result = func(values, labels, ddof=ddof)
    expected = [np_func(values[:4], ddof=ddof), np_func(values[4:], ddof=ddof)]
    assert_allclose(result, expected, rtol=1e-5)


@pytest.mark.parametrize(
    "func, np_func", [(group_nanvar, np.nanvar), (group_nanstd, np.nanstd)]
)
def test_group_var_std_large_float32_group(func, np_func):
    # Accumulating a large float32 group's sum in float32 skews its mean enough to
    # dominate the variance (≈56 instead of ≈1 here).
    rng = np.random.default_rng(0)
    values = (1e4 + rng.standard_normal(100_000)).astype(np.float32)
    labels = np.zeros(values.shape, dtype=np.int64)
    result = func(values, labels)
    expected = np_func(values.astype(np.float64))
    assert_allclose(result, [expected], rtol=1e-3)


@pytest.mark.parametrize(
    "func, np_func", [(group_nanvar, np.nanvar), (group_nanstd, np.nanstd)]
)
@pytest.mark.parametrize("ddof", [0, 1])
def test_group_var_std_outlier_first(func, np_func, ddof):
    # The one-pass sums are shifted by each group's first value. An outlier first
    # leaves the shifted sum of squares far above the centered one, so the pass
    # about the mean is redone; without the redo, float64 is off by ~5e-10.
    rng = np.random.default_rng(0)
    group = 1e9 + rng.standard_normal(100_000)
    group[0] = 1e9 + 1e4
    values = np.concatenate([group, [1.0, 2.0, 4.0]])
    labels = np.array([0] * len(group) + [1, 1, 1])
    result = func(values, labels, ddof=ddof)
    expected = [np_func(group, ddof=ddof), np_func(values[-3:], ddof=ddof)]
    assert_allclose(result, expected, rtol=1e-12)


@pytest.mark.parametrize("func", GROUPED_FUNCS)
def test_num_labels_below_max_label_raises(func):
    """An undersized `num_labels` is refused rather than writing past the result.

    The grouped functions index `out[label]` with no bounds check, so before this was
    validated a label at or past `num_labels` wrote into unrelated memory and the call
    returned a silently wrong array. `group_nansum(np.arange(6.), [0, 0, 1, 1, 5, 5],
    num_labels=2)` returned `[1., 5.]` with label 5's sum written out of bounds.
    """
    values = np.arange(6.0)
    labels = np.array([0, 0, 1, 1, 5, 5])

    with pytest.raises(ValueError, match="num_labels .* must be greater than"):
        func(values, labels, num_labels=2)


@pytest.mark.parametrize("func", [group_nansum, group_nancount])
def test_num_labels_equal_to_max_label_plus_one_is_accepted(func):
    """The boundary case — exactly enough room for the largest label — still works."""
    values = np.arange(6.0)
    labels = np.array([0, 0, 1, 1, 2, 2])

    assert func(values, labels, num_labels=3).shape == (3,)


@pytest.mark.parametrize("func", [group_nansum, group_nancount])
def test_num_labels_with_only_unlabelled_values(func):
    """All-negative labels observe no group, so any `num_labels` is wide enough."""
    values = np.arange(4.0)
    labels = np.full(4, -1)

    assert func(values, labels, num_labels=0).shape == (0,)
    assert_almost_equal(func(values, labels, num_labels=2), np.zeros(2))


@pytest.mark.parametrize("func", GROUPED_FUNCS)
def test_empty_labels(func):
    """Empty input observes no group, with or without an explicit `num_labels`.

    The largest label is computed once for both branches, so `num_labels=None` derives
    zero groups here rather than raising numpy's zero-size reduction error.
    """
    values = np.array([])
    labels = np.array([], dtype=np.int64)

    assert func(values, labels).shape == (0,)
    assert func(values, labels, num_labels=0).shape == (0,)
    assert func(values, labels, num_labels=3).shape == (3,)
