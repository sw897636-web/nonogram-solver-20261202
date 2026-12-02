// Nonogram solver for make.fun bounty nonogram-solver-01-run-20261202.
//
// For each of the 10 instances in /input/<id>/puzzle.txt, writes a grid
// satisfying every row and column clue to /output/<id>/solution.txt
// ('#' filled, '.' empty, one line per row).
//
// Technique: exact line solving by forward/backward DP (forced cells),
// propagation to a fixpoint over dirty rows/columns, single-cell probing
// when few cells are left unknown, and depth-first search that branches
// either on a whole line (when it has few feasible completions) or on one
// cell (chosen by DP marginals). Every budget is counted in work units
// (line solves, nodes) — the program never reads the wall clock, so two
// runs on the same input produce byte-identical output.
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
// solve within any affordable budget, so they get a small cap — otherwise
// four of them would burn the whole 60 s wall for the set and time it out.
const MAX_WORK_PER_INSTANCE = 400000;
const HARD_WORK_PER_INSTANCE = 60000;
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
// Branch list for a stuck grid: pick the line with the fewest unknown
// cells; if it has few completions, branch on the completions, else branch
// on its most balanced unknown cell (DP marginals, likelier value first).
// Returns an array of branch actions:
//   {kind:'cell', cell, value}  (first value tried first; the other second)
//   {kind:'line', isRow, index, starts}
// ---------------------------------------------------------------------------
function branchList(puz, grid, rowU, colU) {
  const { width: W, height: H, rows, cols } = puz;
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
    if (unk === 0 || unk > PROBE_MAX_UNKNOWN) return 'stuck';
    return probe(puz, grid, rowU, colU, work, maxWork);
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
  if (unknownTotal(rowU) > PROBE_MAX_UNKNOWN) maxWork = HARD_WORK_PER_INSTANCE;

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
    // Stuck: descend. (Probing runs only once, at the root: inside the
    // search it fires at nearly every node and costs more than it saves.)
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
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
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

// Solve one instance. Always returns a well-formed grid (never throws):
// the solved grid when found, else the propagated partial grid with
// unknown cells emptied (a valid answer, worth 0 for that instance).
function solveInstance(puz) {
  const { width: W, height: H } = puz;
  const grid = new Int8Array(W * H);
  const rowU = new Int32Array(H).fill(W);
  const colU = new Int32Array(W).fill(H);
  try {
    const solved = search(puz, grid, rowU, colU);
    if (solved && verifyPuzzle(puz, solved)) return solved;
    // Fallback: propagate what we can, empty the rest.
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
    try {
      const puz = readPuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
      const dir = join(OUTPUT_DIR, id);
      mkdirSync(dir, { recursive: true });
      // Emit a well-formed answer first, then overwrite with the real one:
      // no instance is ever left unanswered, whatever happens below.
      writeFileSync(join(dir, 'solution.txt'), gridText(puz, new Int8Array(puz.width * puz.height).fill(EMPTY)));
      const solved = solveInstance(puz);
      if (process.env.MAKEFUN_DEBUG) {
        process.stderr.write(`${id}: ${JSON.stringify(LAST_STATS)}\n`);
      }
      writeFileSync(join(dir, 'solution.txt'), gridText(puz, solved));
    } catch {
      // Even a malformed input must not stop the other instances. If the
      // puzzle could not be parsed at all there is nothing well-formed to
      // write for this id, so it is left to the next instance.
      continue;
    }
  }
}

main();
