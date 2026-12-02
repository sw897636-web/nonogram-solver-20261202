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
  mid-size puzzles that line solving alone cannot finish. Wide-open
  puzzles get a bounded probe slice over the least-unknown rows, and
  the search probes the branch line in small slices at shallow depth.
- Min-conflicts stage, inside the search for wide-open puzzles,
  after probing fails and before the DFS stack: a deterministic
  whole-line local search from an analyze()-marginal majority-bit
  seed, costed by a weighted line DP (isomorphic to analyze()) that
  counts, per line, the minimum flips to a feasible arrangement.
  Each step replaces the worst line with the feasible arrangement
  that most reduces total row + column cost; no randomness, no
  restarts; deterministic stagnation detection gives up after 40
  steps with no total decrease. It shares the work budget with the
  DFS fallback, which gets whatever remains.
- Depth-first search that branches either on a whole line (when it
  has few feasible completions, enumerated leftmost-first) or on one
  cell (chosen by DP marginals, likelier value first).
- Every budget is counted in work units (line solves, search nodes,
  DP calls), never in wall-clock time, so two runs on the same input
  produce byte-identical output. The generous per-instance cap is
  150000 work (the hardest solvable mid-size practice puzzle needs
  80634) so a hard mid-size puzzle just under the 2048-unknown
  threshold cannot eat the 60 s wall. A per-instance `try/catch`
  guarantees a well-formed grid is always emitted for all 10
  instances, even if search runs out of budget (all-dots fallback);
  a malformed `puzzle.txt` (bad header, bad clue, too few lines, or
  a missing file) still gets a well-formed placeholder `solution.txt`
  — the placeholder is written before the parse, and the header is
  validated before any grid is allocated.

## Practice-set results (kit's own checker)

| instances | result | time |
| --- | --- | --- |
| i001–i006 | 6/6 solved (6000/6000) | ~2 s |
| i007–i010 | 0/4 — the 60–70 tier does not yield to this search within an affordable work budget; the min-conflicts stage cuts the row + column conflict from ~4000 to ~800–1200 in ~50 steps but stalls well above 0, and they return the well-formed fallback | ~4 s total |
| **whole set** | **6000/10000** | **~6 s** (limit 60 s) |

Two runs on the practice set are byte-identical. Largest
`solution.txt` is 4,554 bytes (limit 8,192).

Stress test (Quick's 60 s-wall concern): six synthetic mid-tier
puzzles drawn with the kit's own generator (40–50 a side) — four
just under the 2048-unknown threshold (1608–2012 unknowns) — take
12.9 s total; the two hard ones burn the generous cap (150000 work,
~5 s each) and the two solvable ones still solve. A worst-case
10-set (2 small + 2 med-small + 2 hard mids + 4 big) takes 13.6 s,
so even a 2×-slower grader (~27 s) stays well inside the 60 s wall.
Before the cap change the same six mids took 29.7 s (two hard ones
burned 400000 work each, ~13 s each).

## Files

- `main.ts` — the whole solver (plain JavaScript in a `.ts` file,
  Node built-ins only, no dependencies).
- `LICENSE` — MIT, copied from the kit starter.
