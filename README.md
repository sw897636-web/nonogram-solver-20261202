# Nonogram solver — make.fun bounty `nonogram-solver-01-run-20261202`

Node 22 program, run as `node /bot/main.ts`. For each instance
`i001`–`i010` it reads `/input/<id>/puzzle.txt` and writes a grid
satisfying every row and column clue to `/output/<id>/solution.txt`
(`#` filled, `.` empty, one line per row).

## Method

- Exact line solving by forward/backward DP (the cells every
  arrangement of a line agrees on), propagated to a fixpoint over
  dirty rows and columns.
- Single-cell probing (try both values, keep the one that does not
  contradict) when few cells are left unknown — this collapses the
  mid-size puzzles that line solving alone cannot finish.
- Depth-first search that branches either on a whole line (when it
  has few feasible completions, enumerated leftmost-first) or on one
  cell (chosen by DP marginals, likelier value first).
- Every budget is counted in work units (line solves, search nodes),
  never in wall-clock time, so two runs on the same input produce
  byte-identical output. A per-instance `try/catch` guarantees a
  well-formed grid is always emitted for all 10 instances, even if
  search runs out of budget (all-dots fallback).

## Practice-set results (kit's own checker)

| instances | result | time |
| --- | --- | --- |
| i001–i006 | 6/6 solved (6000/6000) | ~8 s |
| i007–i010 | 0/4 — the 60–70 tier does not yield to this search within an affordable work budget; they return the well-formed fallback | ~9 s total |
| **whole set** | **6000/10000** | **~17 s** (limit 60 s) |

Two runs on the practice set are byte-identical. Largest
`solution.txt` is 4,554 bytes (limit 8,192).

## Files

- `main.ts` — the whole solver (plain JavaScript in a `.ts` file,
  Node built-ins only, no dependencies).
- `LICENSE` — MIT, copied from the kit starter.
