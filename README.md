# nonogram-solver-01 — a nonogram solver

An entry for the make.fun **Build the best nonogram solver, 2 December 2026**
competition (`nonogram-solver-01-run-20261202`).

`main.ts` (Node 22, standard library only, deterministic — no clock, no
network, no environment input) solves all 10 instances of a set in one run.
It reads `/input/<id>/puzzle.txt` (width and height, then the block lengths
of every row and every column) and writes `/output/<id>/solution.txt`
(`#` filled, `.` empty, one line per row).

## How it solves

- **Exact line solving:** for every row and column, a dynamic program over
  block placements computes which cells are forced in every placement
  consistent with the cells already known, plus each line's placement count
  and per-cell fill probabilities. Lines are re-solved to a fixed point
  (constraint propagation).
- **Search:** when propagation stalls, the solver branches on the line with
  the fewest placements — enumerating and trying its placements in
  likelihood order when there are few, or on the most balanced unknown cell
  of that line otherwise. The search budget is counted in nodes, never in
  wall time, so two executions write byte-identical outputs.

## Run it locally

```sh
mkdir -p out && MAKEFUN_INPUT_DIR=<kit>/practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Outside the grader's container, `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR`
stand in for `/input` / `/output`.
