"""Tests for how the decorators compile loops (see `NumbaBase`).

A call compiles just the loop numpy would choose when that choice is certain, and
otherwise every loop, leaving numpy to choose. `test_one_loop_matches_every_loop`
checks the first case against the second: on each input, every public function must
return the same values and dtype, or raise the same error, as when each call compiles
every loop.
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


def n_data_arrays(func) -> int:
    if isinstance(func, ndmove | ndmoveexp):
        n_arrays = sum(getattr(t, "ndim", 0) > 0 for t in func.signature[0][:-1])
        # `ndmoveexp` also passes `alpha` as an array.
        return n_arrays - isinstance(func, ndmoveexp)
    return 1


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
            lambda: func(*arrays, window=2, dtype="f8"),
            lambda: func(*arrays[:-1], arrays[-1].tolist(), window=2),
        ]
    if isinstance(func, ndaggregate) and func.supports_ddof:
        return [
            lambda: func(*arrays, axis=-1),
            lambda: func(*arrays, ddof=np.int64(0), axis=-1),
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

    # With numba's disk cache on, every call compiles every loop.
    expected = len(func.signature) if func.cache else 1
    assert n_loops == [expected, expected]
