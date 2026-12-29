import numpy as np
import pytest

from .. import (
    bfill,
    ffill,
    group_nanfirst,
    group_nanlast,
    group_nanmax,
    group_nanmin,
    group_nanstd,
    group_nanvar,
    move_corr,
    move_corrmatrix,
    move_covmatrix,
    move_exp_nancorrmatrix,
    move_exp_nancovmatrix,
    move_std,
    move_var,
    nancorrmatrix,
    nancovmatrix,
)
from .conftest import COMPARISONS, numbagg_group_setup


@pytest.fixture(
    params=[
        (1_000,),
        pytest.param((10_000_000,), marks=pytest.mark.nightly),
        pytest.param((100, 100_000), marks=pytest.mark.slow),
        pytest.param((100, 1000, 1000), marks=pytest.mark.nightly),
        pytest.param((10, 10, 10, 10, 1000), marks=pytest.mark.nightly),
        # Additional matrix-friendly shapes for benchmarking
        pytest.param((20, 1000), marks=pytest.mark.slow),  # 20×20 matrix, larger size
        pytest.param(
            (3, 5000), marks=pytest.mark.slow
        ),  # 3×3 matrix, many observations
    ],
    scope="module",
)
def shape(request):
    return request.param


@pytest.mark.parametrize(
    "library", ["numbagg", "pandas", "bottleneck", "numpy"], indirect=True
)
@pytest.mark.benchmark(
    warmup=True,
    warmup_iterations=1,
)
def test_benchmark_main(benchmark, func, func_callable, shape):
    """
    Main func that benchmarks how fast functions are.
    """
    if func.__name__.startswith("group") and np.prod(shape) > 10_000_000:
        pytest.skip(
            "We're currently skipping the huge arrays with `group` functions, as they're quite slow"
        )
    if func.__name__ in ["allnan", "anynan"]:
        pytest.skip(
            "These functions need a different approach to benchmarking; so we're currently excluding them"
        )
    # Skip matrix functions for very large arrays as they create n×n outputs
    if func.__name__ in [
        "nancorrmatrix",
        "nancovmatrix",
        "move_corrmatrix",
        "move_covmatrix",
        "move_exp_nancorrmatrix",
        "move_exp_nancovmatrix",
    ]:
        # For matrix functions, the output size is proportional to n^2 where n is the second-to-last dimension
        if len(shape) >= 2:
            n_vars = shape[-2]
            if n_vars > 100 or np.prod(shape) > 1_000_000:
                pytest.skip(
                    f"Skipping matrix function benchmark for large array (would create {n_vars}×{n_vars} matrix)"
                )
        # For moving matrix functions, also consider the time dimension
        if func.__name__.startswith("move_") and len(shape) >= 2:
            n_vars = shape[-2]
            n_time = shape[-1]
            # Output is n_time × n_vars × n_vars, so be conservative
            if n_vars > 50 or n_time * n_vars * n_vars > 10_000_000:
                pytest.skip(
                    f"Skipping moving matrix function benchmark for large array (would create {n_time}×{n_vars}×{n_vars} output)"
                )
    benchmark.group = f"{func}|{shape}"
    benchmark(func_callable)


@pytest.mark.parametrize("func", [ffill, bfill], indirect=True)
@pytest.mark.parametrize("shape", [(10, 10, 10, 10, 1000)], indirect=True)
def test_benchmark_f_bfill(benchmark, func_callable):
    """
    Was seeing some weird results for ffill and bfill — bfill was sometimes much faster
    than ffill. We can check this if we see this again.
    """
    benchmark.pedantic(
        func_callable,
        warmup_rounds=1,
        rounds=100,
        iterations=10,
    )


@pytest.mark.parametrize(
    "func",
    [
        nancorrmatrix,
        nancovmatrix,
        move_corrmatrix,
        move_covmatrix,
        move_exp_nancorrmatrix,
        move_exp_nancovmatrix,
    ],
    indirect=True,
)
@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((5, 100000), marks=pytest.mark.slow),  # 5×5 matrix, target ~10ms
        pytest.param((50, 500), marks=pytest.mark.slow),  # 50×50 matrix, target >2ms
        pytest.param(
            (3000, 5, 1000), marks=pytest.mark.slow
        ),  # 3000 independent 5×5 matrices, 1000 obs each, target ~50ms
    ],
    indirect=True,
)
@pytest.mark.parametrize("library", ["numbagg", "pandas", "numpy"], indirect=True)
@pytest.mark.benchmark(warmup=True, warmup_iterations=1)
def test_benchmark_matrix(benchmark, func, func_callable, shape):
    """
    Benchmark matrix functions on matrix-friendly shapes.
    """
    benchmark.group = f"{func}|{shape}"
    benchmark(func_callable)


@pytest.mark.parametrize("func", [move_var, move_std, move_corr], indirect=True)
@pytest.mark.parametrize(
    "shape", [pytest.param((100, 100_000), marks=pytest.mark.slow)], indirect=True
)
@pytest.mark.parametrize("route", ["raw_sums", "shifted"])
@pytest.mark.benchmark(warmup=True, warmup_iterations=1)
def test_benchmark_move_var_route(benchmark, func, array, route):
    """
    `move_var`, `move_std` and `move_corr` run each row on raw sums until a window
    loses precision, then hand the rest of the row to a slower kernel that sums each
    value's deviation from a shift. The `raw_sums` case is the `array` fixture's
    values in [0.1, 1), which never lose precision. The `shifted` case adds 1.75e9 to
    them, so each row hands over at its first window with enough values.
    """
    offset = {"raw_sums": 0.0, "shifted": 1.75e9}[route]
    benchmark.group = f"{func}|{array.shape}|{route}"
    benchmark(COMPARISONS[func]["numbagg"](array + offset))


@pytest.mark.parametrize("func", [group_nanvar, group_nanstd], indirect=True)
@pytest.mark.parametrize(
    "shape", [pytest.param((100, 100_000), marks=pytest.mark.slow)], indirect=True
)
@pytest.mark.parametrize(
    ("route", "offset"),
    [
        pytest.param("one_pass", 0, id="one_pass"),
        pytest.param("second_pass", 1e9, id="second_pass"),
    ],
)
@pytest.mark.benchmark(warmup=True, warmup_iterations=1)
def test_benchmark_group_var_passes(benchmark, func, array, route, offset):
    """
    Time both routes through `group_nanvar` and `group_nanstd`. `array`'s values lie in
    [0.1, 1), a couple of standard deviations from zero, so the first pass keeps enough
    precision and the call ends there. A 1e9 offset puts every group's mean far more
    than ~1,000 standard deviations from zero, so the first pass's sums cancel and the
    call takes a second pass about the means. One such group sends the whole call
    through the second pass, so these two cases cover both routes.
    """
    benchmark.group = f"{func}|{array.shape}|{route}"
    benchmark(numbagg_group_setup(func, array + offset))


@pytest.mark.parametrize(
    "func", [group_nanmin, group_nanmax, group_nanfirst, group_nanlast]
)
@pytest.mark.parametrize(
    "shape", [(1_000,), pytest.param((100, 100_000), marks=pytest.mark.slow)]
)
@pytest.mark.benchmark(warmup=True, warmup_iterations=1)
def test_benchmark_group_bool(benchmark, func, shape):
    """
    Benchmark the grouped functions that keep bool input as bool, since they take a
    different path from the float input `test_benchmark_main` uses.
    """
    values = np.random.RandomState(0).rand(*shape) > 0.5
    labels = np.random.RandomState(1).randint(0, 100, size=shape[-1])
    benchmark.group = f"{func}|bool|{shape}"
    benchmark(func, values, labels, num_labels=100, axis=-1)


# Because this clears the cache, it really slows down running the tests. So we only run
# it selectively.
@pytest.mark.nightly
@pytest.mark.parametrize("shape", [(1, 20)], indirect=True)
def test_benchmark_compile(benchmark, clear_numba_cache, func_callable):
    benchmark.pedantic(func_callable, warmup_rounds=0, rounds=1, iterations=1)
