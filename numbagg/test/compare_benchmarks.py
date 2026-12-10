"""
Compare numbagg's benchmarks on this checkout with another checkout, such as one of
main, and print the comparison as markdown.

Both checkouts run every benchmark in `numbagg/test`, including the compile and nightly
ones, for numbagg's functions only. They take turns, on this machine, so they see the
same hardware and similar load. A benchmark's time in one run is its fastest round, and
its time for a checkout is the median over that checkout's runs. The compile benchmarks
have a single round, so they vary more than the rest.

    uv run python numbagg/test/compare_benchmarks.py ../numbagg  # a checkout of main

Each checkout runs in its own environment, `uv run --directory <checkout>`, so a change
to the dependencies shows too. Pytest's output goes to stderr and the table to stdout.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median


def run_benchmarks(checkout: Path, json_path: Path, pytest_args: list[str]) -> None:
    subprocess.run(
        [
            "uv",
            "run",
            f"--directory={checkout}",
            "pytest",
            "numbagg/test",
            "-q",
            "--run-nightly",
            "--benchmark-enable",
            "--benchmark-only",
            # The other libraries' times don't depend on numbagg's code.
            "-k=not pandas and not bottleneck and not numpy",
            f"--benchmark-json={json_path.resolve()}",
            *pytest_args,
        ],
        check=True,
        stdout=sys.stderr,
    )


def times(json_paths: list[Path]) -> dict[str, float]:
    """Each benchmark's median over the runs of its fastest round, by a label of its
    test ID and the shape of its array."""
    runs: dict[str, list[float]] = defaultdict(list)
    for path in json_paths:
        for benchmark in json.loads(path.read_text())["benchmarks"]:
            shape = (benchmark["params"] or {}).get("shape")
            # The test ID, since some benchmarks rename themselves.
            test_id = benchmark["fullname"].split("::")[-1]
            label = f"`{test_id}`" + (f" {tuple(shape)}" if shape else "")
            runs[label].append(benchmark["stats"]["min"])
    return {label: median(values) for label, values in runs.items()}


def format_time(seconds: float) -> str:
    for unit, scale in [("s", 1), ("ms", 1e-3), ("µs", 1e-6)]:
        if seconds >= scale:
            return f"{seconds / scale:.3g}{unit}"
    return f"{seconds / 1e-9:.3g}ns"


def markdown(base: dict[str, float], head: dict[str, float]) -> str:
    names = sorted(
        base.keys() & head.keys(), key=lambda n: head[n] / base[n], reverse=True
    )
    ratios_by_test: dict[str, list[float]] = defaultdict(list)
    for name in names:
        ratios_by_test[name.strip("`").split("[")[0]].append(head[name] / base[name])

    summary = "\n".join(
        f"| `{test}` | {len(ratios)} | {geometric_mean(ratios):.2f}x | "
        f"{min(ratios):.2f}x | {max(ratios):.2f}x |"
        for test, ratios in ratios_by_test.items()
    )
    rows = "\n".join(
        f"| {name} | {format_time(base[name])} | "
        f"{format_time(head[name])} | {head[name] / base[name]:.2f}x |"
        for name in names
    )
    unmatched = sorted(base.keys() ^ head.keys())
    unmatched_note = (
        f"\n\nOnly one checkout has: {', '.join(unmatched)}" if unmatched else ""
    )
    return f"""\
### Benchmarks against the base

Time on this checkout as a multiple of the base's, so below 1.00x is faster.

| test | benchmarks | geometric mean | fastest | slowest |
|---|--:|--:|--:|--:|
{summary}

<details><summary>Every benchmark, slowest change first</summary>

| benchmark | base | head | head / base |
|---|--:|--:|--:|
{rows}

</details>{unmatched_note}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("base", type=Path, help="Checkout to compare against")
    parser.add_argument(
        "--runs", type=int, default=2, help="Runs of each checkout (default: 2)"
    )
    parser.add_argument("pytest_args", nargs="*", help="Passed to pytest, after a `--`")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        paths: dict[str, list[Path]] = {"base": [], "head": []}
        sides = [("base", args.base), ("head", Path.cwd())]
        for i in range(args.runs):
            # Alternating which checkout goes first balances out drift in the
            # machine's speed over the runs.
            for side, checkout in sides if i % 2 == 0 else sides[::-1]:
                path = Path(tmp) / f"{side}-{i}.json"
                run_benchmarks(checkout, path, args.pytest_args)
                paths[side].append(path)
        print(markdown(times(paths["base"]), times(paths["head"])))


if __name__ == "__main__":
    main()
