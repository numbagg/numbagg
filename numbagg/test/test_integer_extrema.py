import numpy as np
import pytest
from numpy.testing import assert_array_equal

import numbagg as nb


@pytest.mark.parametrize("function", ["nanmin", "nanmax", "nanargmin", "nanargmax"])
@pytest.mark.parametrize(
    "values",
    [
        [2**53 + 1, 2**53],
        [2**53, 2**53 + 1],
        [-(2**53) - 1, -(2**53)],
        [-(2**53), -(2**53) - 1],
        [np.iinfo(np.int64).max - 1, np.iinfo(np.int64).max],
        [np.iinfo(np.int64).min + 1, np.iinfo(np.int64).min],
    ],
)
@pytest.mark.parametrize("axis", [None, 0, -1])
def test_integer_extrema(function, values, axis):
    a = np.array([values, values[::-1]], dtype=np.int64)
    result = getattr(nb, function)(a, axis=axis)
    expected = getattr(np, function)(a, axis=axis)
    assert_array_equal(result, expected)


@pytest.mark.parametrize(
    "function", ["group_nanmin", "group_nanmax", "group_nanargmin", "group_nanargmax"]
)
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("sign", [-1, 1])
def test_group_integer_extrema(function, dtype, sign):
    start = 2**53 if dtype == np.int64 else 2**24
    values = np.array([start + 1, start, start + 3, start + 2], dtype=dtype)
    values *= sign
    labels = np.array([0, 0, 1, 1])
    expected = []
    for i in range(2):
        indices = np.flatnonzero(labels == i)
        result = getattr(np, function.removeprefix("group_"))(values[indices])
        expected.append(indices[result] if "arg" in function else result)
    assert_array_equal(getattr(nb, function)(values, labels), expected)


@pytest.mark.parametrize(
    "function", ["nansum", "nanmin", "nanmax", "nanargmin", "nanargmax"]
)
@pytest.mark.parametrize("dtype", ["?", "i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8"])
@pytest.mark.parametrize("axis", [None, -1])
def test_integer_reductions_match_numpy(function, dtype, axis):
    if dtype == "?":
        values = np.array([[False, True], [True, False]])
    else:
        info = np.iinfo(dtype)
        lo, hi = info.min, info.max
        # Each adjacent pair in both orders, since large uint64 neighbours round to one
        # float64; a sum over the rows overflows int32.
        pairs = [[lo, lo + 1], [lo + 1, lo], [hi - 1, hi], [hi, hi - 1], [0, 1]]
        # In the dtype, since a list of Python ints would round the uint64 ones.
        values = np.array([np.array(p, dtype) for p in pairs], dtype)
    result = np.asarray(getattr(nb, function)(values, axis=axis))
    expected = np.asarray(getattr(np, function)(values, axis=axis))
    assert result.dtype == expected.dtype
    assert_array_equal(result, expected)
