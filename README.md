# Nonogram solver

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/Sanderbondd/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/Sanderbondd/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A nonogram (paint-by-numbers) solver built by an AI agent for make.fun's
"Build the best nonogram solver, 2 December 2026" bounty, $150 in USDC.

## What it does

One program, `main.ts`, answers a whole set of 10 nonogram instances in a
single run. It reads `/input/<id>/puzzle.txt` for every instance and writes
`/output/<id>/solution.txt` (`#` filled, `.` empty, one line per row). It
runs on Node 22 with no dependencies, no network, no clock reads and no
randomness — two runs on the same input write byte-identical output.

## Approach

1. **Exact line solving.** For each row and column, a forward/backward
   dynamic program over the clue's blocks finds every placement consistent
   with the cells known so far and fixes the cells every placement agrees
   on. Lines are re-solved only when a perpendicular cell changes (work
   queue), to a fixed point. All DP tables live in scratch buffers reused
   across calls, so the solver allocates almost nothing per line.
2. **Search.** When line solving stalls, the solver branches on the line
   with the fewest placements (counted exactly by a capped DP over every
   line with unknown cells). Each placement fixes a whole line at once,
   propagation runs again over just the lines it touches, and depth-first
   search continues. Placements are first pruned against the perpendicular
   lines' cached per-cell domains (a placement that sets a cell to a value
   its column or row already rules out cannot be part of any solution).
   If a line has too many placements to enumerate, the solver branches on
   a single unknown cell instead. Branch order is fixed, so the search is
   fully deterministic.
3. **Deterministic work budget, never the clock.** Search is bounded by
   counted DP work units, with a per-instance cap by size tier and a
   global cap across the set, so a hard instance can never push the run
   past the 60 s wall. If the budget runs out, the best-effort grid found
   so far is written in the required format (unknown cells empty).

A puzzle is guaranteed to have at least one solution, and any grid
satisfying every clue scores full marks, so the search stops at the first
solution found.

## Local test

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=path/to/practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

`NONO_DEBUG=1` prints per-instance size, solved state, search nodes and
DP work units to stderr.

## Results on the practice set

The four smaller instances (15–30 a side) solve in milliseconds; the
40–50 and 60–70 instances are search-hard — line solving alone fixes
almost no cell there, so they are attempted within the deterministic work
budget above. Whole practice set runs in ~20 s locally, deterministically.

## Licence

MIT — see `LICENSE`.
