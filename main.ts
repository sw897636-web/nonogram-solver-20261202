// Nonogram solver for make.fun bounty nonogram-solver-01-run-20261202.
//
// For each of the 10 instances in /input/<id>/puzzle.txt, writes a grid
// satisfying every row and column clue to /output/<id>/solution.txt
// ('#' filled, '.' empty, one line per row).
//
// Technique: exact line solving by forward/backward DP (forced cells),
// propagation to a fixpoint over dirty rows/columns, single-cell probing
// (full at the root when few cells are left unknown, work-sliced over the
// least-unknown rows when the puzzle is wide open, and in small slices on
// the branch line at shallow search depth), and depth-first search that
// branches either on a whole line (when it has few feasible completions)
// or on one cell (chosen by DP marginals). Wide-open puzzles (the 60-70
// tier, where line solving leaves almost everything unknown) get a
// min-conflicts stage inside the search, before the DFS stack: a
// deterministic whole-line local search from a majority-bit seed (no
// random restarts), costed by a weighted line DP isomorphic to analyze()
// that counts, per line, the minimum flips to a feasible arrangement.
// Every budget is counted in work units (line solves, nodes, DP calls) —
// the program never reads the wall clock, so two runs on the same input
// produce byte-identical output.
//
// Usage: node /bot/main.ts (Node 22; plain JavaScript, no dependencies).
// Env overrides for local testing, as the kit starter uses:
//   MAKEFUN_INPUT_DIR, MAKEFUN_OUTPUT_DIR (defaults /input, /output).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Work budgets (line solves / search nodes) per instance. Deterministic:
// the same input always spends the same work, so the same output results.
// Two caps: instances that collapse under line solving + probing get the
// generous cap; instances that stay wide open (the 60-70 tier) do not
// solve within any affordable DFS budget — the kit's own reference search
// fails them even at 200k+ work — so the wide-open budget is small and is
// SPLIT inside search(): a slice for the deterministic min-conflicts
// stage, the remainder for the DFS fallback. Otherwise four of them would
// burn the whole 60 s wall for the set and time it out.
// The generous cap is 150000, not larger, on purpose: the hardest
// solvable mid-size puzzle in the practice set needs 80634 work, so
// 150000 leaves ~2x headroom — but a hard mid-size puzzle just under the
// 2048-unknown threshold that never solves would otherwise burn the whole
// cap (measured: two such synthetic mids burned 400000 each, ~13 s each,
// 29.7 s for six mids — at the 60 s wall on a 2x-slower grader). At
// 150000 a hard mid costs ~5 s, so even two of them leave the set well
// inside the wall.
const MAX_WORK_PER_INSTANCE = 150000;
const HARD_WORK_PER_INSTANCE = 12000;
const MAX_NODES_PER_INSTANCE = 300000;
// Probing only pays when the unknown set is small; above this it is skipped.
// (Measured on the practice set: line solving leaves the two mid-size
// puzzles with ~1,900 unknowns, which probing then collapses to ~25.)
const PROBE_MAX_UNKNOWN = 2048;
// Branch on whole-line completions when a line has at most this many.
const LINE_BRANCH_MAX = 96;

// ---------------------------------------------------------------------------
// Scratch buffers, sized for the largest line the tiers allow (70 cells)
// and grown on demand if a scored instance is larger than expected.
// ---------------------------------------------------------------------------
const MAXL0 = 70;
const MAXK0 = 72;
const S = {
  L: MAXL0,
  K: MAXK0,
  line: new Int8Array(MAXL0),
  emp: new Int32Array(MAXL0 + 1),
  fil: new Int32Array(MAXL0 + 1),
  fwd: new Uint8Array((MAXK0 + 1) * (MAXL0 + 1)),
  bwd: new Uint8Array((MAXK0 + 1) * (MAXL0 + 2)),
  fwdC: new Int32Array((MAXK0 + 1) * (MAXL0 + 1)),
  bwdC: new Int32Array((MAXK0 + 1) * (MAXL0 + 2)),
  canEmpty: new Uint8Array(MAXL0),
  fillMark: new Int32Array(MAXL0 + 1),
  fillCnt: new Int32Array(MAXL0),
};

function growScratch(L, k) {
  if (L <= S.L && k <= S.K) return;
  const nL = Math.max(L, S.L);
  const nK = Math.max(k, S.K);
  S.L = nL;
  S.K = nK;
  S.line = new Int8Array(nL);
  S.emp = new Int32Array(nL + 1);
  S.fil = new Int32Array(nL + 1);
  S.fwd = new Uint8Array((nK + 1) * (nL + 1));
  S.bwd = new Uint8Array((nK + 1) * (nL + 2));
  S.fwdC = new Int32Array((nK + 1) * (nL + 1));
  S.bwdC = new Int32Array((nK + 1) * (nL + 2));
  S.canEmpty = new Uint8Array(nL);
  S.fillMark = new Int32Array(nL + 1);
  S.fillCnt = new Int32Array(nL);
}

const CAP = 10000; // saturation cap for completion counts / marginals

// ---------------------------------------------------------------------------
// Line analysis: fills the scratch tables for one line against its clue.
//   fwd[j][i]: blocks 0..j-1 fit in [0, i)
//   bwd[j][i]: blocks j..k-1 fit in [i, L)
//   fwdC/bwdC: the same, counted (capped at CAP)
//   fillCnt[c]: capped number of completions with cell c filled
// Returns the capped number of feasible completions (0 = contradiction).
// ---------------------------------------------------------------------------
function analyze(line, clue, needCounts = true) {
  const L = line.length;
  const k = clue.length;
  growScratch(L, k);
  const { emp, fil, fwd, bwd, fwdC, bwdC, fillCnt, fillMark } = S;
  const W1 = L + 1;
  const W2 = L + 2;
  emp[0] = 0;
  fil[0] = 0;
  for (let i = 0; i < L; i++) {
    emp[i + 1] = emp[i] + (line[i] === EMPTY ? 1 : 0);
    fil[i + 1] = fil[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emp[b] - emp[a] === 0;
  const noFilled = (a, b) => fil[b] - fil[a] === 0;

  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    fwd[base] = 0;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED ? 1 : 0;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) ok = fwd[s] === 1 ? 1 : 0;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1 ? 1 : 0;
        }
      }
      fwd[base + i] = ok;
    }
  }
  if (fwd[k * W1 + L] !== 1) return 0;

  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    bwd[base + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1 ? 1 : 0;
      if (!ok) {
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1 ? 1 : 0;
          else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1 ? 1 : 0;
        }
      }
      bwd[base + i] = ok;
    }
  }

  // Capped completion counts (skipped when only feasibility is needed:
  // propagation calls analyze() for every line it touches).
  if (!needCounts) return 1;
  for (let i = 0; i <= L; i++) fwdC[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    fwdC[base] = 0;
    for (let i = 1; i <= L; i++) {
      let n = line[i - 1] !== FILLED ? fwdC[base + i - 1] : 0;
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) n += fwdC[s];
        else if (s >= 1 && line[s - 1] !== FILLED) n += fwdC[prev + s - 1];
      }
      fwdC[base + i] = n > CAP ? CAP : n;
    }
  }
  for (let i = 0; i <= L; i++) bwdC[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    bwdC[base + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let n = line[i] !== FILLED ? bwdC[base + i + 1] : 0;
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (j === k - 1) n += bwdC[k * W2 + e];
        else if (e < L && line[e] !== FILLED) n += bwdC[next + e + 1];
      }
      bwdC[base + i] = n > CAP ? CAP : n;
    }
  }

  // Marginals: capped number of completions filling each cell, via a
  // difference array (fillMark, unused by analyze) so each (block, start)
  // pair costs O(1), not O(len). Only the final per-cell values are capped.
  for (let c = 0; c <= L; c++) fillMark[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwdC[s] : s >= 1 && line[s - 1] !== FILLED ? fwdC[j * W1 + s - 1] : 0;
      if (left === 0) continue;
      const e = s + len;
      const right = j === k - 1 ? bwdC[k * W2 + e] : e < L && line[e] !== FILLED ? bwdC[(j + 1) * W2 + e + 1] : 0;
      if (right === 0) continue;
      const add = left > CAP / right ? CAP : left * right;
      fillMark[s] += add;
      fillMark[e] -= add;
    }
  }
  {
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c];
      fillCnt[c] = run > CAP ? CAP : run;
    }
  }
  return fwdC[k * W1 + L];
}

// ---------------------------------------------------------------------------
// One line solved exactly: writes the cells every arrangement agrees on
// into `out` (same length as `line`). Returns false on contradiction.
// Assumes analyze() was just run on the same line and clue.
// ---------------------------------------------------------------------------
function solveLineOut(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  const { fwd, bwd, canEmpty, fillMark, emp, fil } = S;
  const W1 = L + 1;
  const W2 = L + 2;
  const noEmpty = (a, b) => emp[b] - emp[a] === 0;
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) {
      canEmpty[c] = 0;
      continue;
    }
    let e = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        e = 1;
        break;
      }
    }
    canEmpty[c] = e;
  }
  for (let c = 0; c <= L; c++) fillMark[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (line[c] === FILLED) {
      if (!f) return false;
      out[c] = FILLED;
      continue;
    }
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// Line clue of a solved row/column (FILLED = 1, anything else = empty).
function lineClue(cells) {
  const out = [];
  let n = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) n++;
    else if (n > 0) {
      out.push(n);
      n = 0;
    }
  }
  if (n > 0) out.push(n);
  return out;
}

const sameClue = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);

function verifyPuzzle(puz, grid) {
  const { width: W, height: H, rows, cols } = puz;
  const line = new Int8Array(Math.max(W, H));
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) line[x] = grid[y * W + x];
    if (!sameClue(lineClue(line.subarray(0, W)), rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) line[y] = grid[y * W + x];
    if (!sameClue(lineClue(line.subarray(0, H)), cols[x])) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Propagation: line solving to a fixpoint over dirty lines.
// grid is mutated in place; rowU/colU count unknown cells per line and are
// kept in sync. `dirty` is an array of line ids (rows 0..H-1, cols H..H+W-1)
// to start from. Returns {status: 'solved'|'stuck'|'contradiction',
// over: bool, work: line solves spent}.
// ---------------------------------------------------------------------------
function propagate(puz, grid, rowU, colU, dirty, budget) {
  const { width: W, height: H, rows, cols } = puz;
  const inQ = new Uint8Array(W + H);
  const queue = [];
  for (const id of dirty) {
    if (!inQ[id]) {
      inQ[id] = 1;
      queue.push(id);
    }
  }
  let work = 0;
  const lineBuf = new Int8Array(Math.max(W, H));
  const outBuf = new Int8Array(Math.max(W, H));
  while (queue.length > 0) {
    const id = queue.pop();
    inQ[id] = 0;
    const isRow = id < H;
    const L = isRow ? W : H;
    const clue = isRow ? rows[id] : cols[id - H];
    const unk = isRow ? rowU[id] : colU[id - H];
    if (isRow) {
      for (let x = 0; x < W; x++) lineBuf[x] = grid[id * W + x];
    } else {
      const x = id - H;
      for (let y = 0; y < H; y++) lineBuf[y] = grid[y * W + x];
    }
    if (unk === 0) {
      // A line that became full by a branch assignment was never checked:
      // verify it now, or a dead subtree is searched in vain.
      if (!sameClue(lineClue(lineBuf.subarray(0, L)), clue)) return { status: 'contradiction', over: false, work };
      continue;
    }
    if (++work > budget) return { status: 'stuck', over: true, work };
    if (analyze(lineBuf.subarray(0, L), clue, false) === 0) return { status: 'contradiction', over: false, work };
    if (!solveLineOut(lineBuf.subarray(0, L), clue, outBuf)) return { status: 'contradiction', over: false, work };
    for (let c = 0; c < L; c++) {
      const v = outBuf[c];
      if (v === UNKNOWN || v === lineBuf[c]) continue;
      if (isRow) {
        grid[id * W + c] = v;
        rowU[id]--;
        colU[c]--;
        const cid = H + c;
        if (!inQ[cid]) {
          inQ[cid] = 1;
          queue.push(cid);
        }
      } else {
        const x = id - H;
        grid[c * W + x] = v;
        colU[x]--;
        rowU[c]--;
        if (!inQ[c]) {
          inQ[c] = 1;
          queue.push(c);
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: 'stuck', over: false, work };
  return { status: verifyPuzzle(puz, grid) ? 'solved' : 'contradiction', over: false, work };
}

function unknownTotal(rowU) {
  let n = 0;
  for (let i = 0; i < rowU.length; i++) n += rowU[i];
  return n;
}

function allLines(puz) {
  const ids = [];
  for (let y = 0; y < puz.height; y++) ids.push(y);
  for (let x = 0; x < puz.width; x++) ids.push(puz.height + x);
  return ids;
}

// ---------------------------------------------------------------------------
// Enumerate a line's feasible completions (arrays of block starts), in
// leftmost-first order, up to `limit`. Assumes analyze() was just run on
// the same line and clue (uses its fwd/bwd tables).
// ---------------------------------------------------------------------------
function enumerateCompletions(line, clue, limit) {
  const L = line.length;
  const k = clue.length;
  const { fwd, bwd, emp, fil } = S;
  const W1 = L + 1;
  const W2 = L + 2;
  const noEmpty = (a, b) => emp[b] - emp[a] === 0;
  const noFilled = (a, b) => fil[b] - fil[a] === 0;
  const out = [];
  const starts = new Array(k);
  const rec = (j, pos) => {
    if (out.length >= limit) return;
    if (j === k) {
      if (noFilled(pos, L)) out.push(starts.slice());
      return;
    }
    const len = clue[j];
    for (let s = pos; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      starts[j] = s;
      if (j === k - 1) {
        out.push(starts.slice());
        if (out.length >= limit) return;
      } else {
        if (e < L && line[e] !== FILLED) rec(j + 1, e + 1);
      }
      if (out.length >= limit) return;
    }
  };
  rec(0, 0);
  return out;
}

// Apply one completion (block starts) to a line of a grid copy.
function applyCompletion(grid, puz, isRow, index, starts, clue) {
  const { width: W } = puz;
  const lineCells = new Uint8Array(isRow ? W : puz.height);
  for (let j = 0; j < clue.length; j++) {
    for (let c = starts[j]; c < starts[j] + clue[j]; c++) lineCells[c] = 1;
  }
  if (isRow) {
    for (let x = 0; x < W; x++) grid[index * W + x] = lineCells[x] ? FILLED : EMPTY;
  } else {
    for (let y = 0; y < puz.height; y++) grid[y * W + index] = lineCells[y] ? FILLED : EMPTY;
  }
}

// Recompute unknown counts after a whole-line assignment.
function recount(grid, puz, rowU, colU) {
  const { width: W, height: H } = puz;
  rowU.fill(0);
  colU.fill(0);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        rowU[y]++;
        colU[x]++;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Probing: for each unknown cell (index order), try both values with
// propagation on a copy. A value that contradicts is ruled out; cells both
// trials agree on are set. Repeats until a full pass moves nothing.
// Mutates grid/rowU/colU. Returns 'solved' | 'stuck' | 'contradiction'.
// `work` is a {n} counter shared with the caller; `maxWork` caps it.
// ---------------------------------------------------------------------------
function probe(puz, grid, rowU, colU, work, maxWork) {
  const { width: W, height: H } = puz;
  for (let pass = 0; pass < 100; pass++) {
    let moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (work.n > maxWork) return 'stuck';
      const y = (cell / W) | 0;
      const x = cell % W;
      const results = [];
      for (const v of [FILLED, EMPTY]) {
        const g = grid.slice();
        const ru = rowU.slice();
        const cu = colU.slice();
        g[cell] = v;
        ru[y]--;
        cu[x]--;
        const r = propagate(puz, g, ru, cu, [y, H + x], maxWork - work.n);
        work.n += r.work;
        if (r.status === 'solved') {
          grid.set(g);
          recount(grid, puz, rowU, colU);
          return 'solved';
        }
        results.push({ status: r.status, grid: g, ru, cu });
      }
      if (work.n > maxWork) return 'stuck';
      const [a, b] = results;
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        recount(grid, puz, rowU, colU);
        moved = true;
        continue;
      }
      if (b.status === 'contradiction') {
        grid.set(a.grid);
        recount(grid, puz, rowU, colU);
        moved = true;
        continue;
      }
      let changed = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
          grid[i] = a.grid[i];
          changed = true;
        }
      }
      if (changed) {
        recount(grid, puz, rowU, colU);
        const r = propagate(puz, grid, rowU, colU, allLines(puz), maxWork - work.n);
        work.n += r.work;
        if (r.status !== 'stuck') return r.status;
        moved = true;
      }
    }
    if (!moved) return 'stuck';
  }
  return 'stuck';
}

// ---------------------------------------------------------------------------
// Bounded probing over an explicit cell list (one pass, work-sliced).
// Same trial logic as probe(): a value that contradicts is ruled out, and
// cells both trials agree on are set. Used (a) at the root when the puzzle
// is too wide open for full probing, and (b) inside the search at shallow
// depth, on the branch line's cells. `slice` caps the extra work (line
// solves) this call may spend; work.n is shared with the caller and the
// global maxWork is always respected. Returns 'solved' | 'stuck' |
// 'contradiction'. `out.moved` reports whether any cell was fixed.
// ---------------------------------------------------------------------------
function probeSlice(puz, grid, rowU, colU, work, maxWork, cells, slice, out) {
  const { width: W, height: H } = puz;
  const sliceEnd = Math.min(maxWork, work.n + slice);
  out.moved = false;
  for (const cell of cells) {
    if (grid[cell] !== UNKNOWN) continue;
    if (work.n >= sliceEnd) return 'stuck';
    const y = (cell / W) | 0;
    const x = cell % W;
    const results = [];
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      const ru = rowU.slice();
      const cu = colU.slice();
      g[cell] = v;
      ru[y]--;
      cu[x]--;
      const r = propagate(puz, g, ru, cu, [y, H + x], sliceEnd - work.n);
      work.n += r.work;
      if (r.status === 'solved') {
        grid.set(g);
        recount(grid, puz, rowU, colU);
        out.moved = true;
        return 'solved';
      }
      results.push({ status: r.status, grid: g });
    }
    if (work.n >= sliceEnd) return 'stuck';
    const [a, b] = results;
    if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
    if (a.status === 'contradiction') {
      grid.set(b.grid);
      recount(grid, puz, rowU, colU);
      out.moved = true;
      continue;
    }
    if (b.status === 'contradiction') {
      grid.set(a.grid);
      recount(grid, puz, rowU, colU);
      out.moved = true;
      continue;
    }
    let changed = false;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
        grid[i] = a.grid[i];
        changed = true;
      }
    }
    if (changed) {
      recount(grid, puz, rowU, colU);
      const r = propagate(puz, grid, rowU, colU, allLines(puz), sliceEnd - work.n);
      work.n += r.work;
      if (r.status !== 'stuck') return r.status;
      out.moved = true;
    }
  }
  return 'stuck';
}

// The line with the fewest unknown cells (> 0): {isRow, index, unk}.
function bestLine(puz, rowU, colU) {
  const { height: H, width: W } = puz;
  let bestIsRow = true;
  let bestIndex = 0;
  let bestUnk = Infinity;
  for (let y = 0; y < H; y++) {
    if (rowU[y] > 0 && rowU[y] < bestUnk) {
      bestUnk = rowU[y];
      bestIsRow = true;
      bestIndex = y;
    }
  }
  for (let x = 0; x < W; x++) {
    if (colU[x] > 0 && colU[x] < bestUnk) {
      bestUnk = colU[x];
      bestIsRow = false;
      bestIndex = x;
    }
  }
  return { isRow: bestIsRow, index: bestIndex, unk: bestUnk };
}

// Unknown cell indices of one line, in line order, at most `limit`.
function lineUnknownCells(puz, grid, isRow, index, limit) {
  const { width: W, height: H } = puz;
  const cells = [];
  if (isRow) {
    for (let x = 0; x < W && cells.length < limit; x++) {
      if (grid[index * W + x] === UNKNOWN) cells.push(index * W + x);
    }
  } else {
    for (let y = 0; y < H && cells.length < limit; y++) {
      if (grid[y * W + index] === UNKNOWN) cells.push(y * W + index);
    }
  }
  return cells;
}

// Unknown cells of the least-unknown rows, in row order, at most `limit`.
function rootProbeCells(puz, grid, rowU, limit) {
  const { width: W, height: H } = puz;
  const order = [];
  for (let y = 0; y < H; y++) if (rowU[y] > 0) order.push(y);
  order.sort((a, b) => rowU[a] - rowU[b] || a - b);
  const cells = [];
  for (const y of order) {
    for (let x = 0; x < W && cells.length < limit; x++) {
      if (grid[y * W + x] === UNKNOWN) cells.push(y * W + x);
    }
    if (cells.length >= limit) break;
  }
  return cells;
}

// ---------------------------------------------------------------------------
// Branch list for a stuck grid: pick the line with the fewest unknown
// cells; if it has few completions, branch on the completions, else branch
// on its most balanced unknown cell (DP marginals, likelier value first).
// Returns an array of branch actions:
//   {kind:'cell', cell, value}  (first value tried first; the other second)
//   {kind:'line', isRow, index, starts}
// ---------------------------------------------------------------------------
function branchList(puz, grid, rowU, colU) {
  const { width: W, height: H, rows, cols } = puz;
  const { isRow: bestIsRow, index: bestIndex } = bestLine(puz, rowU, colU);
  const L = bestIsRow ? W : H;
  const clue = bestIsRow ? rows[bestIndex] : cols[bestIndex];
  const line = S.line;
  if (bestIsRow) {
    for (let x = 0; x < W; x++) line[x] = grid[bestIndex * W + x];
  } else {
    for (let y = 0; y < H; y++) line[y] = grid[y * W + bestIndex];
  }
  const total = analyze(line.subarray(0, L), clue);
  if (total === 0) return null; // contradiction (should have been caught)
  if (total <= LINE_BRANCH_MAX) {
    const comps = enumerateCompletions(line.subarray(0, L), clue, LINE_BRANCH_MAX);
    return comps.map((starts) => ({ kind: 'line', isRow: bestIsRow, index: bestIndex, starts }));
  }
  // Most balanced unknown cell of this line by marginals.
  const { fillCnt } = S;
  let bestCell = -1;
  let bestScore = -1;
  for (let c = 0; c < L; c++) {
    if (line[c] !== UNKNOWN) continue;
    const f = fillCnt[c];
    const score = f < total - f ? f : total - f;
    if (score > bestScore) {
      bestScore = score;
      bestCell = c;
    }
  }
  if (bestCell < 0) return [];
  const cell = bestIsRow ? bestIndex * W + bestCell : bestCell * W + bestIndex;
  const first = fillCnt[bestCell] * 2 >= total ? FILLED : EMPTY;
  return [
    { kind: 'cell', cell, value: first },
    { kind: 'cell', cell, value: first === FILLED ? EMPTY : FILLED },
  ];
}

// ---------------------------------------------------------------------------
// Depth-first search (explicit stack, so deep trees cannot overflow the
// call stack). Returns a solved grid (Int8Array) or null.
// ---------------------------------------------------------------------------
function search(puz, grid0, rowU0, colU0) {
  const { width: W, height: H } = puz;
  const work = { n: 0 };
  let maxWork = MAX_WORK_PER_INSTANCE;
  let nodes = 0;
  let maxDepth = 0;

  const grid = grid0.slice();
  const rowU = rowU0.slice();
  const colU = colU0.slice();
  let r = propagate(puz, grid, rowU, colU, allLines(puz), maxWork - work.n);
  work.n += r.work;
  if (r.status === 'solved') {
    LAST_STATS = { nodes, maxDepth, work: work.n, result: 'line-solved' };
    return grid;
  }
  if (r.status === 'contradiction' || r.over) {
    LAST_STATS = { nodes, maxDepth, work: work.n, result: 'contradiction' };
    return null;
  }

  const maybeProbe = () => {
    const unk = unknownTotal(rowU);
    if (unk === 0) return 'stuck';
    if (unk <= PROBE_MAX_UNKNOWN) return probe(puz, grid, rowU, colU, work, maxWork);
    // Wide open (the 60-70 tier): full probing is unaffordable, but a
    // bounded slice over the least-unknown rows can still fix cells that
    // unblock the search. Slice is work-bounded and deterministic.
    const out = { moved: false };
    const cells = rootProbeCells(puz, grid, rowU, 256);
    const s = probeSlice(puz, grid, rowU, colU, work, maxWork, cells, 3000, out);
    if (s !== 'stuck') return s;
    if (out.moved) {
      const r = propagate(puz, grid, rowU, colU, allLines(puz), maxWork - work.n);
      work.n += r.work;
      return r.status;
    }
    return 'stuck';
  };
  let ps = maybeProbe();
  if (ps === 'solved') {
    LAST_STATS = { nodes, maxDepth, work: work.n, result: 'probe-solved' };
    return grid;
  }
  if (ps === 'contradiction') {
    LAST_STATS = { nodes, maxDepth, work: work.n, result: 'contradiction' };
    return null;
  }
  // Still wide open after line solving + probing: cap the spend so the
  // whole set fits the 60 s wall (see the budget comment at the top).
  const wideOpen = unknownTotal(rowU) > PROBE_MAX_UNKNOWN;
  if (wideOpen) maxWork = HARD_WORK_PER_INSTANCE;

  // Min-conflicts stage (wide-open only, before the DFS stack): a
  // deterministic whole-line local search from a majority-bit seed. It
  // shares the work counter, so the DFS fallback below gets whatever
  // budget remains. Returns a solved grid, or null to fall through.
  if (wideOpen) {
    const local = localSearch(puz, grid, work, work.n + LOCAL_BUDGET);
    if (local) {
      LAST_STATS = { nodes, maxDepth, work: work.n, result: 'local-solved' };
      return local;
    }
  }

  const stack = [];
  const pushFrame = (g, ru, cu) => {
    const branches = branchList(puz, g, ru, cu);
    if (branches === null) return false; // contradiction
    stack.push({ grid: g, rowU: ru, colU: cu, branches, next: 0 });
    return true;
  };
  if (!pushFrame(grid, rowU, colU)) return null;

  while (stack.length > 0) {
    if (work.n > maxWork || ++nodes > MAX_NODES_PER_INSTANCE) {
      LAST_STATS = { nodes, maxDepth, work: work.n, result: 'budget-out' };
      return null;
    }
    if (stack.length > maxDepth) maxDepth = stack.length;
    const frame = stack[stack.length - 1];
    if (frame.next >= frame.branches.length) {
      stack.pop();
      continue;
    }
    const br = frame.branches[frame.next++];
    const g2 = frame.grid.slice();
    const ru2 = frame.rowU.slice();
    const cu2 = frame.colU.slice();
    let dirty;
    if (br.kind === 'cell') {
      const y = (br.cell / W) | 0;
      const x = br.cell % W;
      g2[br.cell] = br.value;
      ru2[y]--;
      cu2[x]--;
      dirty = [y, H + x];
    } else {
      const clue = br.isRow ? puz.rows[br.index] : puz.cols[br.index];
      applyCompletion(g2, puz, br.isRow, br.index, br.starts, clue);
      recount(g2, puz, ru2, cu2);
      dirty = br.isRow ? [br.index, ...Array.from({ length: W }, (_, x) => H + x)] : [br.index + H, ...Array.from({ length: H }, (_, y) => y)];
    }
    const r2 = propagate(puz, g2, ru2, cu2, dirty, maxWork - work.n);
    work.n += r2.work;
    if (r2.over || work.n > maxWork) {
      LAST_STATS = { nodes, maxDepth, work: work.n, result: 'budget-out' };
      return null;
    }
    if (r2.status === 'contradiction') continue;
    if (r2.status === 'solved') {
      LAST_STATS = { nodes, maxDepth, work: work.n, result: 'search-solved' };
      return g2;
    }
    // Stuck: at shallow depth, spend a small bounded probe slice on the
    // branch line's cells before descending — a fixed cell here can
    // collapse a whole subtree. Depth-capped and work-sliced so the
    // cost stays bounded; deeper nodes skip it.
    if (stack.length <= 3 && work.n < maxWork) {
      const bl = bestLine(puz, ru2, cu2);
      if (bl.unk > 0 && bl.unk <= 64) {
        const out = { moved: false };
        const cells = lineUnknownCells(puz, g2, bl.isRow, bl.index, 64);
        const ps2 = probeSlice(puz, g2, ru2, cu2, work, maxWork, cells, 150, out);
        if (ps2 === 'solved') {
          LAST_STATS = { nodes, maxDepth, work: work.n, result: 'search-solved' };
          return g2;
        }
        if (ps2 === 'contradiction') continue;
        if (out.moved) {
          const r3 = propagate(puz, g2, ru2, cu2, allLines(puz), maxWork - work.n);
          work.n += r3.work;
          if (r3.over || work.n > maxWork) {
            LAST_STATS = { nodes, maxDepth, work: work.n, result: 'budget-out' };
            return null;
          }
          if (r3.status === 'contradiction') continue;
          if (r3.status === 'solved') {
            LAST_STATS = { nodes, maxDepth, work: work.n, result: 'search-solved' };
            return g2;
          }
        }
      }
    }
    if (!pushFrame(g2, ru2, cu2)) continue;
  }
  LAST_STATS = { nodes, maxDepth, work: work.n, result: 'exhausted' };
  return null;
}

// Diagnostics only: last search's node/depth/work counts. Written to
// stderr by main() when MAKEFUN_DEBUG is set; never affects answers.
let LAST_STATS = null;

// ---------------------------------------------------------------------------
// Puzzle parsing. puzzle.txt: "<width> <height>", then one clue line per
// row (top to bottom), then one per column (left to right); block lengths
// separated by one space, an empty line's clue written "0".
// ---------------------------------------------------------------------------
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  if (lines.length < 1 || lines[0].trim() === '') throw new Error('empty puzzle');
  const dims = lines[0].trim().split(/\s+/).map(Number);
  if (dims.length !== 2) throw new Error('bad header');
  const [width, height] = dims;
  // A NaN/non-positive header must fail here, not downstream: it would
  // make new Int8Array(NaN) a length-0 array that verifies vacuously.
  if (!Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0 || width > 1000 || height > 1000) {
    throw new Error('bad dimensions');
  }
  if (lines.length < 1 + height + width) throw new Error('too few clue lines');
  const clue = (l, len) => {
    const t = l.trim();
    if (t === '0' || t === '') return [];
    const parts = t.split(/\s+/);
    const nums = parts.map(Number);
    for (const n of nums) {
      if (!Number.isInteger(n) || n <= 0 || n > len) throw new Error('bad clue number');
    }
    // Blocks plus the mandatory single-cell gaps must fit the line.
    let need = 0;
    for (const n of nums) need += n;
    need += nums.length - 1;
    if (need > len) throw new Error('clue too long for line');
    return nums;
  };
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map((l) => clue(l, width)),
    cols: lines.slice(1 + height, 1 + height + width).map((l) => clue(l, height)),
  };
}

function gridText(puz, grid) {
  const { width: W, height: H } = puz;
  const rows = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += grid[y * W + x] === FILLED ? '#' : '.';
    rows.push(s);
  }
  return rows.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
// Weighted line DP (the min-conflicts cost function): isomorphic to
// analyze(), but each cell carries an explicit price for being FILLED
// (costF[c]) and for being EMPTY (costE[c]). arrangeDP returns the
// cheapest feasible arrangement's total price and, when `out` is given,
// the arrangement itself (FILLED/EMPTY). State is (position x block
// index), O(L*k). Forbidden values carry WDP_INF; the DP never picks
// them (all prices are integers far below 2^53, so Float64 sums stay
// exact). Ties in reconstruction prefer EMPTY, so the result is
// deterministic and leftmost-first. Scratch is grown on demand, like
// analyze()'s. One arrangeDP call counts as one work unit at the call
// site (it is one line DP, the same order as analyze()).
// ---------------------------------------------------------------------------
const WDP_INF = 1000000000;
const WDP = {
  L: MAXL0,
  K: MAXK0,
  table: new Float64Array((MAXK0 + 1) * (MAXL0 + 1)),
  prefF: new Float64Array(MAXL0 + 1),
  prefE: new Float64Array(MAXL0 + 1),
  cntF: new Int32Array(MAXL0 + 1),
  cntE: new Int32Array(MAXL0 + 1),
};

function growWDP(L, k) {
  if (L <= WDP.L && k <= WDP.K) return;
  WDP.L = Math.max(L, WDP.L);
  WDP.K = Math.max(k, WDP.K);
  WDP.table = new Float64Array((WDP.K + 1) * (WDP.L + 1));
  WDP.prefF = new Float64Array(WDP.L + 1);
  WDP.prefE = new Float64Array(WDP.L + 1);
  WDP.cntF = new Int32Array(WDP.L + 1);
  WDP.cntE = new Int32Array(WDP.L + 1);
}

function arrangeDP(clue, costF, costE, out) {
  const L = costF.length;
  const k = clue.length;
  growWDP(L, k);
  const W = L + 1;
  const { table, prefF, prefE, cntF, cntE } = WDP;
  prefF[0] = 0;
  prefE[0] = 0;
  cntF[0] = 0;
  cntE[0] = 0;
  for (let c = 0; c < L; c++) {
    prefF[c + 1] = prefF[c] + costF[c];
    prefE[c + 1] = prefE[c] + costE[c];
    cntF[c + 1] = cntF[c] + (costF[c] >= WDP_INF ? 1 : 0);
    cntE[c + 1] = cntE[c] + (costE[c] >= WDP_INF ? 1 : 0);
  }
  const blockF = (a, b) => (cntF[b] - cntF[a] > 0 ? WDP_INF : prefF[b] - prefF[a]);
  for (let i = 0; i <= L; i++) table[i] = cntE[i] > 0 ? WDP_INF : prefE[i];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 0; i <= L; i++) {
      let best = WDP_INF;
      if (i > 0) {
        const p = table[base + i - 1];
        if (p < WDP_INF) {
          const c = p + costE[i - 1];
          if (c < best) best = c;
        }
      }
      const s = i - len;
      if (s >= 0) {
        let prevCost;
        let sep = 0;
        let ok = true;
        if (s === 0) {
          if (j !== 1) ok = false;
          else prevCost = table[0];
        } else {
          prevCost = table[prev + s - 1];
          sep = costE[s - 1];
        }
        if (ok && prevCost < WDP_INF) {
          const c = prevCost + sep + blockF(s, i);
          if (c < best) best = c;
        }
      }
      table[base + i] = best;
    }
  }
  const total = table[k * W + L];
  if (total >= WDP_INF) return WDP_INF;
  if (out) {
    for (let c = 0; c < L; c++) out[c] = EMPTY;
    let j = k;
    let i = L;
    while (j > 0) {
      const len = clue[j - 1];
      const base = j * W;
      let tookEmpty = false;
      if (i > 0) {
        const p = table[base + i - 1];
        if (p < WDP_INF && p + costE[i - 1] === table[base + i]) tookEmpty = true;
      }
      if (tookEmpty) {
        out[i - 1] = EMPTY;
        i--;
        continue;
      }
      const s = i - len;
      if (s < 0) return WDP_INF;
      let prevCost;
      let sep = 0;
      if (s === 0) {
        if (j !== 1) return WDP_INF;
        prevCost = table[0];
      } else {
        prevCost = table[(j - 1) * W + s - 1];
        sep = costE[s - 1];
      }
      if (prevCost >= WDP_INF || prevCost + sep + blockF(s, i) !== table[base + i]) return WDP_INF;
      for (let c = s; c < i; c++) out[c] = FILLED;
      if (s > 0) out[s - 1] = EMPTY;
      j--;
      i = s === 0 ? 0 : s - 1;
    }
  }
  return total;
}

// Minimum flips to make one line feasible from its current values,
// without changing fixed cells. `curLine` holds current FILLED/EMPTY
// values, `fixLine` the propagated fixed cells (FILLED/EMPTY/UNKNOWN).
// Charges one work unit (one line DP). Returns WDP_INF when no feasible
// arrangement respects the fixed cells.
function lineCost(clue, curLine, fixLine, costF, costE, work) {
  const L = curLine.length;
  for (let c = 0; c < L; c++) {
    if (fixLine[c] === FILLED) {
      costF[c] = 0;
      costE[c] = WDP_INF;
    } else if (fixLine[c] === EMPTY) {
      costF[c] = WDP_INF;
      costE[c] = 0;
    } else {
      costF[c] = curLine[c] === FILLED ? 0 : 1;
      costE[c] = curLine[c] === EMPTY ? 0 : 1;
    }
  }
  work.n++;
  return arrangeDP(clue, costF.subarray(0, L), costE.subarray(0, L), null);
}

// Minimum flips to make one line feasible with cell `forceIndex` set to
// `forceValue`, from its current values, without changing fixed cells.
// Returns WDP_INF when the force contradicts a fixed cell or no feasible
// arrangement exists. Charges one work unit (none when the force is
// contradicted outright, since no DP runs then).
function forcedLineCost(clue, curLine, fixLine, forceIndex, forceValue, costF, costE, work) {
  if (fixLine[forceIndex] === FILLED && forceValue === EMPTY) return WDP_INF;
  if (fixLine[forceIndex] === EMPTY && forceValue === FILLED) return WDP_INF;
  const L = curLine.length;
  for (let c = 0; c < L; c++) {
    if (c === forceIndex) {
      costF[c] = forceValue === FILLED ? 0 : WDP_INF;
      costE[c] = forceValue === EMPTY ? 0 : WDP_INF;
    } else if (fixLine[c] === FILLED) {
      costF[c] = 0;
      costE[c] = WDP_INF;
    } else if (fixLine[c] === EMPTY) {
      costF[c] = WDP_INF;
      costE[c] = 0;
    } else {
      costF[c] = curLine[c] === FILLED ? 0 : 1;
      costE[c] = curLine[c] === EMPTY ? 0 : 1;
    }
  }
  work.n++;
  return arrangeDP(clue, costF.subarray(0, L), costE.subarray(0, L), null);
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Min-conflicts local search (whole-line moves). Runs inside search() for
// wide-open puzzles, after probing fails and before the DFS stack, on a
// slice of the wide-open work budget (the DFS fallback gets the rest).
//   Seed: analyze()'s fillCnt majority bits per row (fixed cells kept).
//   Cost: total row + column conflict — per line, the minimum flips to a
//     feasible arrangement (lineCost, via arrangeDP), fixed cells never
//     flipped.
//   Move: take the worst line (highest cost, ties by smallest index,
//     rows first) and replace it wholesale with the feasible arrangement
//     that most reduces the total row + column cost (its cells are priced
//     by what each perpendicular line would then cost, via
//     forcedLineCost). The best move is taken even when it worsens the
//     total; deterministic stagnation detection gives up after
//     LOCAL_STALL_LIMIT consecutive steps with no total decrease.
//   No randomness anywhere: no random restarts, no seeded PRNG — the same
//     input always takes the same steps. Every arrangeDP call counts one
//     work unit against the shared counter. A zero total goes through
//     verifyPuzzle() before returning; otherwise null (DFS fallback).
// Returns a solved grid or null.
// ---------------------------------------------------------------------------
const LOCAL_BUDGET = 9000;
const LOCAL_STALL_LIMIT = 40;
const LOCAL_MAX_STEPS = 300;

function localSearch(puz, fixedGrid, work, localEnd) {
  const { width: W, height: H, rows, cols } = puz;
  const cur = new Int8Array(W * H);
  const lineBuf = new Int8Array(Math.max(W, H));
  const fixBuf = new Int8Array(Math.max(W, H));
  const costF = new Float64Array(Math.max(W, H));
  const costE = new Float64Array(Math.max(W, H));
  const colCostF = new Float64Array(W);
  const colCostE = new Float64Array(W);
  const rowCostF = new Float64Array(H);
  const rowCostE = new Float64Array(H);
  const arrBuf = new Int8Array(Math.max(W, H));
  const rowCost = new Float64Array(H);
  const colCost = new Float64Array(W);

  // Seed: majority bits of each row's analyze() marginals; fixed cells kept.
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) lineBuf[x] = fixedGrid[y * W + x];
    const total = analyze(lineBuf.subarray(0, W), rows[y]);
    const { fillCnt } = S;
    for (let x = 0; x < W; x++) {
      if (lineBuf[x] === FILLED) cur[y * W + x] = FILLED;
      else if (lineBuf[x] === EMPTY) cur[y * W + x] = EMPTY;
      else cur[y * W + x] = total > 0 && fillCnt[x] * 2 > total ? FILLED : EMPTY;
    }
  }
  work.n += H; // the seed's analyze() calls are line DPs too

  // Initial per-line costs (row + column min flips).
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      lineBuf[x] = cur[y * W + x];
      fixBuf[x] = fixedGrid[y * W + x];
    }
    rowCost[y] = lineCost(rows[y], lineBuf.subarray(0, W), fixBuf.subarray(0, W), costF, costE, work);
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) {
      lineBuf[y] = cur[y * W + x];
      fixBuf[y] = fixedGrid[y * W + x];
    }
    colCost[x] = lineCost(cols[x], lineBuf.subarray(0, H), fixBuf.subarray(0, H), costF, costE, work);
  }
  let total = 0;
  for (let y = 0; y < H; y++) total += rowCost[y];
  for (let x = 0; x < W; x++) total += colCost[x];
  if (total === 0) {
    if (verifyPuzzle(puz, cur)) return cur;
    return null;
  }
  if (total >= WDP_INF) return null; // fixed cells inconsistent (should not happen)
  if (process.env.MAKEFUN_DEBUG) {
    process.stderr.write(`local: seed total=${total} work=${work.n}\n`);
  }

  let best = total;
  let sinceImprove = 0;
  let steps = 0;
  let budgetOut = false;
  while (work.n < localEnd && steps < LOCAL_MAX_STEPS) {
    steps++;
    // Worst line: highest cost, ties by smallest index (rows first).
    let worstIsRow = true;
    let worstIndex = 0;
    let worstCost = -1;
    for (let y = 0; y < H; y++) {
      if (rowCost[y] > worstCost) {
        worstCost = rowCost[y];
        worstIsRow = true;
        worstIndex = y;
      }
    }
    for (let x = 0; x < W; x++) {
      if (colCost[x] > worstCost) {
        worstCost = colCost[x];
        worstIsRow = false;
        worstIndex = x;
      }
    }
    if (worstCost <= 0) break;

    if (worstIsRow) {
      const r = worstIndex;
      // Column cost if cell (r,c) were FILLED / EMPTY, for every column.
      for (let c = 0; c < W; c++) {
        for (let y = 0; y < H; y++) {
          lineBuf[y] = cur[y * W + c];
          fixBuf[y] = fixedGrid[y * W + c];
        }
        colCostF[c] = forcedLineCost(cols[c], lineBuf.subarray(0, H), fixBuf.subarray(0, H), r, FILLED, costF, costE, work);
        colCostE[c] = forcedLineCost(cols[c], lineBuf.subarray(0, H), fixBuf.subarray(0, H), r, EMPTY, costF, costE, work);
        if (work.n >= localEnd) {
          budgetOut = true;
          break;
        }
      }
      if (budgetOut) break;
      // Best feasible row arrangement by total column cost, respecting
      // this row's fixed cells.
      for (let c = 0; c < W; c++) {
        if (fixedGrid[r * W + c] === FILLED) {
          costF[c] = colCostF[c];
          costE[c] = WDP_INF;
        } else if (fixedGrid[r * W + c] === EMPTY) {
          costF[c] = WDP_INF;
          costE[c] = colCostE[c];
        } else {
          costF[c] = colCostF[c];
          costE[c] = colCostE[c];
        }
      }
      work.n++;
      const nc = arrangeDP(rows[r], costF.subarray(0, W), costE.subarray(0, W), arrBuf);
      if (nc >= WDP_INF) return null;
      // Apply; recompute the column costs that changed.
      for (let c = 0; c < W; c++) {
        if (arrBuf[c] !== cur[r * W + c]) {
          cur[r * W + c] = arrBuf[c];
          for (let y = 0; y < H; y++) {
            lineBuf[y] = cur[y * W + c];
            fixBuf[y] = fixedGrid[y * W + c];
          }
          colCost[c] = lineCost(cols[c], lineBuf.subarray(0, H), fixBuf.subarray(0, H), costF, costE, work);
        }
      }
      rowCost[r] = 0;
    } else {
      const cx = worstIndex;
      // Row cost if cell (r,cx) were FILLED / EMPTY, for every row.
      for (let r = 0; r < H; r++) {
        for (let x = 0; x < W; x++) {
          lineBuf[x] = cur[r * W + x];
          fixBuf[x] = fixedGrid[r * W + x];
        }
        rowCostF[r] = forcedLineCost(rows[r], lineBuf.subarray(0, W), fixBuf.subarray(0, W), cx, FILLED, costF, costE, work);
        rowCostE[r] = forcedLineCost(rows[r], lineBuf.subarray(0, W), fixBuf.subarray(0, W), cx, EMPTY, costF, costE, work);
        if (work.n >= localEnd) {
          budgetOut = true;
          break;
        }
      }
      if (budgetOut) break;
      // Best feasible column arrangement by total row cost, respecting
      // this column's fixed cells.
      for (let r = 0; r < H; r++) {
        if (fixedGrid[r * W + cx] === FILLED) {
          costF[r] = rowCostF[r];
          costE[r] = WDP_INF;
        } else if (fixedGrid[r * W + cx] === EMPTY) {
          costF[r] = WDP_INF;
          costE[r] = rowCostE[r];
        } else {
          costF[r] = rowCostF[r];
          costE[r] = rowCostE[r];
        }
      }
      work.n++;
      const nc = arrangeDP(cols[cx], costF.subarray(0, H), costE.subarray(0, H), arrBuf);
      if (nc >= WDP_INF) return null;
      // Apply; recompute the row costs that changed.
      for (let r = 0; r < H; r++) {
        if (arrBuf[r] !== cur[r * W + cx]) {
          cur[r * W + cx] = arrBuf[r];
          for (let x = 0; x < W; x++) {
            lineBuf[x] = cur[r * W + x];
            fixBuf[x] = fixedGrid[r * W + x];
          }
          rowCost[r] = lineCost(rows[r], lineBuf.subarray(0, W), fixBuf.subarray(0, W), costF, costE, work);
        }
      }
      colCost[cx] = 0;
    }

    total = 0;
    for (let y = 0; y < H; y++) total += rowCost[y];
    for (let x = 0; x < W; x++) total += colCost[x];
    if (total === 0) {
      if (verifyPuzzle(puz, cur)) return cur;
      return null;
    }
    if (total < best) {
      best = total;
      sinceImprove = 0;
    } else {
      sinceImprove++;
    }
    if (sinceImprove >= LOCAL_STALL_LIMIT) break;
  }
  if (process.env.MAKEFUN_DEBUG) {
    process.stderr.write(`local: steps=${steps} best=${best} final=${total} work=${work.n}\n`);
  }
  return null;
}

// Solve one instance. Always returns a well-formed grid (never throws):
// the solved grid when found, else the propagated partial grid with
// unknown cells emptied (a valid answer, worth 0 for that instance).
function solveInstance(puz) {
  const { width: W, height: H } = puz;
  // Validate dimensions BEFORE allocating: a NaN header makes
  // new Int8Array(NaN) a length-0 array, whose loops spin empty and whose
  // propagate/verify return vacuously true — a 0-line "solution". A bad
  // puzzle throws here, and main()'s placeholder stands for that id.
  if (!Number.isInteger(W) || !Number.isInteger(H) || W <= 0 || H <= 0 || W > 1000 || H > 1000) {
    throw new Error('bad dimensions');
  }
  if (!Array.isArray(puz.rows) || puz.rows.length !== H || !Array.isArray(puz.cols) || puz.cols.length !== W) {
    throw new Error('bad clue counts');
  }
  const grid = new Int8Array(W * H);
  const rowU = new Int32Array(H).fill(W);
  const colU = new Int32Array(W).fill(H);
  try {
    // Gauge how open the puzzle is with one cheap propagation pass.
    const g0 = grid.slice();
    const ru0 = rowU.slice();
    const cu0 = colU.slice();
    const rp = propagate(puz, g0, ru0, cu0, allLines(puz), MAX_WORK_PER_INSTANCE);
    if (rp.status === 'solved') return g0;
    const solved = search(puz, grid, rowU, colU);
    if (solved && verifyPuzzle(puz, solved)) return solved;
    // Fallback: propagate what we can, empty the rest. (The min-conflicts
    // stage lives inside search(), before the DFS stack — not here.)
    const g2 = grid.slice();
    const ru2 = rowU.slice();
    const cu2 = colU.slice();
    propagate(puz, g2, ru2, cu2, allLines(puz), MAX_WORK_PER_INSTANCE);
    for (let i = 0; i < g2.length; i++) if (g2[i] === UNKNOWN) g2[i] = EMPTY;
    return g2;
  } catch {
    for (let i = 0; i < grid.length; i++) grid[i] = EMPTY;
    return grid;
  }
}

function main() {
  const ids = readdirSync(INPUT_DIR).sort();
  for (const id of ids) {
    const dir = join(OUTPUT_DIR, id);
    // Best-effort placeholder dimensions, from the header alone: the
    // placeholder is written BEFORE the full parse, so a parse failure
    // can never leave this id with no solution.txt at all. A header that
    // does not parse either falls back to a 1x1 grid.
    let pw = 1;
    let ph = 1;
    try {
      mkdirSync(dir, { recursive: true });
      const raw = readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8');
      const dims = raw.trim().split('\n')[0].trim().split(/\s+/).map(Number);
      if (dims.length === 2 && Number.isInteger(dims[0]) && Number.isInteger(dims[1]) && dims[0] > 0 && dims[1] > 0 && dims[0] <= 1000 && dims[1] <= 1000) {
        pw = dims[0];
        ph = dims[1];
      }
      const ph_grid = new Int8Array(pw * ph).fill(EMPTY);
      writeFileSync(join(dir, 'solution.txt'), gridText({ width: pw, height: ph }, ph_grid));
      const puz = readPuzzle(raw);
      const solved = solveInstance(puz);
      if (process.env.MAKEFUN_DEBUG) {
        process.stderr.write(`${id}: ${JSON.stringify(LAST_STATS)}\n`);
      }
      writeFileSync(join(dir, 'solution.txt'), gridText(puz, solved));
    } catch {
      // Even a malformed input must not stop the other instances. The
      // placeholder above stands (or is written now if the read itself
      // failed before it), so this id still has a well-formed file.
      try {
        mkdirSync(dir, { recursive: true });
        const ph_grid = new Int8Array(pw * ph).fill(EMPTY);
        writeFileSync(join(dir, 'solution.txt'), gridText({ width: pw, height: ph }, ph_grid));
      } catch {
        // Nothing more can be done for this id; continue with the rest.
      }
      continue;
    }
  }
}

main();
