---
name: running-tend
description: numbagg-specific guidance for tend CI workflows. Adds a standing exception for filing issues in other repos, which CI workflow to watch, the command timeout the long benchmark job needs when polling CI, nightly-survey expectations, and dependency management including the weekly `uv lock --upgrade` refresh on top of the bundled tend-ci-runner skills. Use when operating in CI.
---

# Running Tend — numbagg

Tend-specific CI guidance. Project conventions are in AGENTS.md.

## Filing issues in other repos

Standing exception granted: file directly in agent-equipped targets (per
**Filing issues** in the bundled `/tend-ci-runner:act-in-other-repos` skill)
without asking permission here first. The default rule (open an issue here asking
permission first) still applies when the target shows no agent signals.

## CI workflows

- **Test** — the main CI workflow (`test.yaml`). Runs tests, linting,
  benchmarks. tend-ci-failures watches this workflow on `main`, filing
  a `tend-ci-failure` report issue when it fails; opening that issue
  starts tend-triage.

## CI polling

The `Test` workflow's `benchmark` job runs ~17 min, so a gated poll here
takes that long; that is expected. Run the bundled
`/tend-ci-runner:monitor-ci` poll once, in the foreground, with a command
timeout above 20 min. The poll has no time limit of its own, so a shorter
command timeout ends it before the benchmark settles and leaves the verdict
unverified.

## Nightly rolling survey

`tend runtime nightly-survey-files` outputs no files on several of its
28 buckets — this repo tracks only a few dozen files, so some daily
buckets have no files assigned. Empty output is expected; treat it as
"no survey today" and move on to the next step rather than re-running
the command or debugging it.

## Dependency management

Dependencies are managed in `pyproject.toml` with `uv`. Dependabot pins
one version for every Python that `requires-python` covers, so once a
package drops a Python version this repo still supports, Dependabot can
no longer update it and the newer-Python side of `uv.lock` stops moving.

The weekly run refreshes the lock itself: on a branch from the default
branch, run `uv lock --upgrade`. If `uv.lock` is unchanged, there is
nothing to do. If it changed, open a PR with it, or update the open
lock-refresh PR rather than opening a second. Before opening, run
`uv run pre-commit run --all-files` and `pytest -W error` on the oldest
and newest supported Pythons (`uv run --python 3.X pytest -W error`), and
fix in the same PR whatever the new versions break. The PR body lists the
notable version moves per Python fork.
