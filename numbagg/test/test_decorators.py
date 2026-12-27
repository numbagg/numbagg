"""Tests for how the decorators compile loops (see `NumbaBase`).

A call compiles just the loop numpy would choose when that choice is certain, and
otherwise every loop, leaving numpy to choose. `test_one_loop_matches_every_loop`
checks the first case against the second: on each input, every public function must
return the same values and dtype, or raise the same error, as when each call compiles
every loop.

`float_loops` gives each integer dtype a loop of its own that returns float64.
`test_integer_input_matches_its_float64_cast` checks that integer input picks that
loop and gets exactly the result of the input cast to float64.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_array_equal

import numbagg
from numbagg.decorators import (
    NumbaBase,
    groupndreduce,
    ndaggregate,
    ndfill,
    ndmove,
    ndmoveexp,
    ndreduce,
)

from .conftest import n_data_arrays

DTYPES = ["?", "i1", "i2", "u2", "i4", "i8", "u8", "f2", "f4", "f8", ">f4", ">i8"]
DTYPES += ["c16", "O", "M8[ns]"]
PAIR_DTYPES = ["?", "i2", "u2", "i4", "u8", "f2", "f4", "f8"]

# `groupndreduce` and `ndfill` build the one loop a call needs from its dtypes.
FUNCS = list(
    dict.fromkeys(
        f
        for f in (getattr(numbagg, name) for name in numbagg.__all__)
        if isinstance(f, NumbaBase) and not isinstance(f, groupndreduce | ndfill)
    )
)


def calls(func, arrays):
    """Calls of `func` on `arrays`: an ordinary one, and others whose numpy scalar
    parameters, keyword arguments or list operands bear on numpy's choice of loop."""
    name = func.__name__
    if name == "nanquantile":
        return [lambda: func(*arrays, [0.25, 0.5], axis=-1)]
    if "matrix" in name:
        kwargs: dict = {"alpha": 0.5} if "exp" in name else {}
        if "move" in name and "exp" not in name:
            kwargs["window"] = 2
        return [
            lambda: func(*arrays, **kwargs),
            lambda: func(*arrays, **kwargs, dtype="f8"),
        ]
    if isinstance(func, ndmoveexp):
        return [
            lambda: func(*arrays, alpha=0.5),
            lambda: func(*arrays, alpha=0.5, dtype="f8"),
        ]
    if isinstance(func, ndmove):
        return [
            lambda: func(*arrays, window=2),
            lambda: func(*arrays, window=np.int64(2)),
            lambda: func(*arrays, window=np.int32(2)),
            lambda: func(*arrays, window=2, dtype="f8"),
            lambda: func(*arrays[:-1], arrays[-1].tolist(), window=2),
        ]
    if isinstance(func, ndaggregate) and func.supports_ddof:
        return [
            lambda: func(*arrays, axis=-1),
            lambda: func(*arrays, ddof=np.int64(0), axis=-1),
            lambda: func(*arrays, ddof=np.int32(0), axis=-1),
            lambda: func(*arrays, ddof=np.array(1), axis=-1),
            lambda: func(*arrays, ddof=2**31, axis=-1),
        ]
    variants = [lambda: func(*arrays, axis=-1)]
    if isinstance(func, ndreduce):
        variants.append(lambda: func(*arrays, np.empty(3), axis=-1))
    if not isinstance(arrays[0], np.ndarray):
        # Without an axis to move, these reach the gufunc unconverted.
        variants += [lambda: func(*arrays), lambda: func(*arrays, axis=())]
    return variants


def inputs(n: int):
    """Lists of `n` operands, each labelled by its dtypes."""
    if n > 1:
        for dtypes in itertools.product(PAIR_DTYPES, repeat=n):
            yield dtypes, [np.arange(1, 13).reshape(3, 4).astype(d) for d in dtypes]
        return
    for dtype in DTYPES:
        yield dtype, [np.arange(1, 13).reshape(3, 4).astype(dtype)]
    # Operands without a numpy dtype, which numpy converts itself.
    yield "Int64", [pd.array(range(1, 13), dtype="Int64")]
    yield "memoryview", [np.arange(1, 13).reshape(3, 4).astype("i2").data]


def outcomes(func) -> list:
    results = []
    for label, arrays in inputs(n_data_arrays(func)):
        for call in calls(func, arrays):
            try:
                results.append((label, np.asarray(call())))
            except Exception as e:
                results.append((label, type(e)))
    return results


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("func", FUNCS, ids=lambda f: f.__name__)
def test_one_loop_matches_every_loop(func, monkeypatch):
    actual = outcomes(func)
    # Forget the gufuncs `actual`'s calls looked up, so these calls look them up again.
    func._gufunc_for.cache_clear()
    monkeypatch.setattr(NumbaBase, "_loops", lambda self, *_: tuple(self.signature))
    expected = outcomes(func)

    for (dtypes, a), (_, e) in zip(actual, expected, strict=True):
        if isinstance(e, type) or isinstance(a, type):
            assert a == e, dtypes
        else:
            assert a.dtype == e.dtype, dtypes
            assert_array_equal(a, e, err_msg=str(dtypes))


@pytest.mark.parametrize("func", FUNCS, ids=lambda f: f.__name__)
def test_float_input_compiles_one_loop(func, clear_numba_cache, monkeypatch):
    n_loops = []
    gufunc = func.gufunc

    def record(*args, **kwargs):
        compiled = gufunc(*args, **kwargs)
        n_loops.append(compiled.ntypes)
        return compiled

    monkeypatch.setattr(func, "gufunc", record)
    for dtype in ["f4", "f8"]:
        arrays = [np.arange(1, 13).reshape(3, 4).astype(dtype)] * n_data_arrays(func)
        calls(func, arrays)[0]()

    assert n_loops == [1, 1]


@pytest.mark.parametrize(
    ("func", "kwargs"),
    [
        (numbagg.nanvar, {"ddof": np.int32(1)}),
        (numbagg.nanvar, {"ddof": np.array(1)}),
        (numbagg.move_mean, {"window": np.int32(2)}),
    ],
    ids=["ddof-int32", "ddof-0d-array", "window-int32"],
)
def test_fixed_dtype_parameter_compiles_one_loop(
    func, kwargs, clear_numba_cache, monkeypatch
):
    # `ddof` and `window` have the same dtype in every loop, so they can't choose
    # the loop, and a numpy scalar of another dtype still compiles just one.
    n_loops = []
    gufunc = func.gufunc

    def record(*args, **kw):
        compiled = gufunc(*args, **kw)
        n_loops.append(compiled.ntypes)
        return compiled

    monkeypatch.setattr(func, "gufunc", record)
    func(np.arange(1.0, 13).reshape(3, 4), axis=-1, **kwargs)

    assert n_loops == [1]


# The functions whose loops `float_loops` builds.
FLOAT_FUNCS = [
    f
    for f in FUNCS
    if f.__module__ != "numbagg.funcs"
    or f.__name__ in ("nanmean", "nanvar", "nanstd", "nancorrmatrix", "nancovmatrix")
]


@pytest.mark.slow
@pytest.mark.parametrize("func", FLOAT_FUNCS, ids=lambda f: f.__name__)
@pytest.mark.parametrize("dtype", ["?", "i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8"])
def test_integer_input_matches_its_float64_cast(func, dtype, monkeypatch):
    compiled_loops = []
    gufunc = func.gufunc

    def record(*args, **kwargs):
        compiled = gufunc(*args, **kwargs)
        compiled_loops.append(compiled.types)
        return compiled

    rng = np.random.default_rng(0)
    if dtype == "?":
        values = rng.integers(0, 2, size=(3, 12))
    else:
        # The extremes, whose products overflow 64-bit integers.
        info = np.iinfo(dtype)
        # In the dtype, since a list of Python ints would round the uint64 ones.
        extremes = np.array(
            [info.min, info.min + 1, 0, 1, info.max - 1, info.max], dtype
        )
        values = rng.choice(extremes, (3, 12))
    arrays = [values.astype(dtype)] * n_data_arrays(func)
    expected = calls(func, [a.astype("f8") for a in arrays])[0]()

    func._gufunc_for.cache_clear()
    monkeypatch.setattr(func, "gufunc", record)
    actual = calls(func, arrays)[0]()

    assert actual.dtype == np.float64
    assert_array_equal(actual, expected)
    # The input's own loop, rather than every loop and a cast copy of the input.
    [[loop]] = compiled_loops
    assert loop[0] == np.dtype(dtype).char
