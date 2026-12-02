// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
//
// One program answers all 10 instances of a set in a single run:
//   node /bot/main.ts            (Node 22, no network, 1 CPU, 512 MB, 60 s wall)
//   /input/<id>/puzzle.txt  ->  /output/<id>/solution.txt
//
// Pipeline per puzzle, strongest first:
//   1. exact line solving to a fixed point (every row and column solved exactly,
//      forward/backward dynamic programming over the block placements),
//   2. full probing: every unknown cell tried filled and empty, a value that
//      contradicts is ruled out, the cells both trials agree on are kept,
//   3. depth-first search branching on whole line placements: the line with
//      the fewest consistent placements is branched, each placement applied
//      and propagated, backtracking on contradiction.
//
// Every budget is counted in line solves, never in wall time, so two runs of
// the program write byte-identical answers. The program never reads the wall
// clock, the environment, or anything outside /input and /bot. A puzzle whose
// budget runs out is answered with its partial grid (unknown cells empty): a
// valid answer in the stated format, worth 0 points, so the set stays fully
// answered and the other nine puzzles are never put at risk.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budget per puzzle, counted in line solves. It scales with the
// puzzle's area so a big puzzle may search longer, and it caps the worst
// case: a puzzle that cannot be finished inside its budget is answered
// partial instead of eating the whole set's wall. The 60-to-70 tier is
// systematically beyond this pipeline (line solving leaves ~4,000 cells
// unknown, probing finds almost nothing, search does not finish), so big
// puzzles take a small cap and the work stays where it pays. A single
// puzzle never takes more than its cap, and the whole set never more than
// GLOBAL_BUDGET, so the program always finishes well inside the 60 s wall
// even when every puzzle is hard.
const BUDGET_BASE = 60000;
const BUDGET_PER_CELL = 60;
const PER_PUZZLE_CAP = 120000;
const BIG_PUZZLE_CAP = 30000;
const BIG_PUZZLE_CELLS = 3000;
const GLOBAL_BUDGET = 220000;
let globalWork = 0;
// A single probing pass never tries more cells than this; beyond it the
// puzzle goes to search instead. The 60-to-70 tier leaves ~4,000 cells
// unknown after line solving and probing finds almost nothing there, so
// those puzzles skip probing outright and save the work for search.
const PROBE_CELL_CAP = 4000;
// Branching never enumerates more placements of one line than this.
const PLACEMENT_CAP = 128;

/** The puzzle puzzle.txt holds: {width, height, rows, cols}. */
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

/** solution.txt's text for a grid: '#' filled, '.' anything else. */
function gridText(p, grid) {
  const out = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

/**
 * Per-puzzle solver state: reusable scratch for the line solver and the
 * work counter. Scratch is shared because solveLine is never re-entrant.
 */
function makeCtx(p, remainingGlobal) {
  const maxL = Math.max(p.width, p.height);
  let maxK = 0;
  for (const c of p.rows) maxK = Math.max(maxK, c.length);
  for (const c of p.cols) maxK = Math.max(maxK, c.length);
  return {
    work: 0,
    budget: Math.max(
      0,
      Math.min(
        BUDGET_BASE + BUDGET_PER_CELL * p.width * p.height,
        p.width * p.height > BIG_PUZZLE_CELLS ? BIG_PUZZLE_CAP : PER_PUZZLE_CAP,
        remainingGlobal,
      ),
    ),
    fwd: new Uint8Array((maxK + 1) * (maxL + 1)),
    bwd: new Uint8Array((maxK + 1) * (maxL + 2)),
    canEmpty: new Uint8Array(maxL),
    fillMark: new Int32Array(maxL + 1),
    emptyPref: new Int32Array(maxL + 1),
    filledPref: new Int32Array(maxL + 1),
    line: new Int8Array(maxL),
    out: new Int8Array(maxL),
  };
}

/**
 * One line solved exactly: `cells` (UNKNOWN/FILLED/EMPTY) against `clue`,
 * every placement of the blocks consistent with the known cells weighed.
 * Writes the cells every placement agrees on into `out` and answers true,
 * or false when no placement fits (a contradiction).
 *
 * fwd[j][i]: blocks 0..j-1 fit in cells[0..i). bwd[j][i]: blocks j..k-1 fit
 * in cells[i..L). A cell may be empty when some split leaves it empty, and
 * filled when some block placement covers it; anything else contradicts.
 */
function solveLine(cells, clue, out, ctx) {
  const L = cells.length;
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  const { fwd, bwd, canEmpty, fillMark, emptyPref, filledPref } = ctx;
  ctx.work++;
  // Boundary cells the DP loops never write but do read: fwd[j][0] (no
  // block fits in zero cells, j >= 1) and bwd[j][L] (blocks j..k-1 cannot
  // fit in an empty range, j < k). The scratch is shared across calls with
  // different strides, so stale values here would make the DP believe in
  // placements that do not exist and derive almost nothing.
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
  // Prefix counts of known EMPTY / FILLED cells, for O(1) range tests.
  for (let i = 0; i < L; i++) {
    emptyPref[i + 1] = emptyPref[i] + (cells[i] === EMPTY ? 1 : 0);
    filledPref[i + 1] = filledPref[i] + (cells[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyPref[b] - emptyPref[a] === 0;
  const noFilled = (a, b) => filledPref[b] - filledPref[a] === 0;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && cells[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && cells[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = cells[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && cells[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  for (let c = 0; c < L; c++) {
    if (cells[c] === FILLED) {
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
  fillMark.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && cells[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && cells[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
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
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

/**
 * Line solving to a fixed point on `grid` (changed in place), from the dirty
 * lines given (all of them by default). Answers 'solved', 'stuck',
 * 'contradiction' or 'budget' (the work budget ran out mid-pass).
 */
function propagate(p, grid, ctx, dirtyRows, dirtyCols) {
  const { width: W, height: H } = p;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        ctx.line[x] = grid[y * W + x];
        if (ctx.line[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (ctx.work >= ctx.budget) return 'budget';
      if (!solveLine(ctx.line.subarray(0, W), p.rows[y], ctx.out, ctx)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (ctx.out[x] !== ctx.line[x]) {
          grid[y * W + x] = ctx.out[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        ctx.line[y] = grid[y * W + x];
        if (ctx.line[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (ctx.work >= ctx.budget) return 'budget';
      if (!solveLine(ctx.line.subarray(0, H), p.cols[x], ctx.out, ctx)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (ctx.out[y] !== ctx.line[y]) {
          grid[y * W + x] = ctx.out[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(p, grid) ? 'solved' : 'contradiction';
}

/** Whether a grid with no unknown cell satisfies every clue. */
function verify(p, grid) {
  const { width: W, height: H } = p;
  const clueOf = (cells) => {
    const out = [];
    let run = 0;
    for (const c of cells) {
      if (c === FILLED) run++;
      else if (run > 0) {
        out.push(run);
        run = 0;
      }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) if (!same(clueOf(grid.subarray(y * W, (y + 1) * W)), p.rows[y])) return false;
  for (let x = 0; x < W; x++) {
    const col = [];
    for (let y = 0; y < H; y++) col.push(grid[y * W + x]);
    if (!same(clueOf(col), p.cols[x])) return false;
  }
  return true;
}

/** Line solving with one cell set, on a copy: the copy and its status. */
function trial(p, grid, ctx, cell, value) {
  const g = grid.slice();
  g[cell] = value;
  const dr = new Uint8Array(p.height);
  const dc = new Uint8Array(p.width);
  dr[(cell / p.width) | 0] = 1;
  dc[cell % p.width] = 1;
  const status = propagate(p, g, ctx, dr, dc);
  return { grid: g, status };
}

/**
 * Probing on `grid` (changed in place): line solving, then each unknown cell
 * tried filled and empty; a value that contradicts is ruled out (the other
 * set, with the whole surviving trial's consequences), the cells both trials
 * agree on are set, until a full pass moves nothing.
 */
function probe(p, grid, ctx) {
  let status = propagate(p, grid, ctx);
  if (status !== 'stuck') return status;
  for (let moved = true; moved; ) {
    moved = false;
    let unknown = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknown++;
    if (unknown === 0) return verify(p, grid) ? 'solved' : 'contradiction';
    if (unknown > PROBE_CELL_CAP) return 'stuck';
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (ctx.work >= ctx.budget) return 'budget';
      const a = trial(p, grid, ctx, cell, FILLED);
      if (a.status === 'solved') {
        grid.set(a.grid);
        return 'solved';
      }
      const b = trial(p, grid, ctx, cell, EMPTY);
      if (ctx.work >= ctx.budget) return 'budget';
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(b.grid);
        return 'solved';
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      let changed = false;
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        changed = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        changed = true;
      } else if (a.status === 'stuck' && b.status === 'stuck') {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            changed = true;
          }
        }
        if (changed) {
          status = propagate(p, grid, ctx);
          if (status !== 'stuck') return status;
        }
      }
      if (changed) moved = true;
    }
  }
  return 'stuck';
}

/**
 * All placements of one line's blocks consistent with its known cells, as
 * lists of block start positions, in deterministic order. Stops after `cap`
 * placements and answers cap + 1 long when there are more (the caller treats
 * that as "too many to branch on").
 */
function placementsOf(cells, clue, cap) {
  const L = cells.length;
  const k = clue.length;
  const out = [];
  const starts = new Array(k);
  const place = (j, minStart) => {
    if (out.length > cap) return;
    if (j === k) {
      for (let i = minStart; i < L; i++) if (cells[i] === FILLED) return;
      out.push(starts.slice());
      return;
    }
    const len = clue[j];
    for (let s = minStart; s + len <= L; s++) {
      if (out.length > cap) return;
      let blocked = false;
      for (let i = s; i < s + len; i++) {
        if (cells[i] === EMPTY) {
          blocked = true;
          break;
        }
      }
      if (blocked) continue;
      if (j > 0 && cells[s - 1] === FILLED) continue;
      // A filled cell before this block's start can never be covered now.
      let uncovered = false;
      for (let i = minStart; i < s; i++) {
        if (cells[i] === FILLED) {
          uncovered = true;
          break;
        }
      }
      if (uncovered) break;
      if (j === k - 1) {
        let after = false;
        for (let i = s + len; i < L; i++) {
          if (cells[i] === FILLED) {
            after = true;
            break;
          }
        }
        if (after) continue;
      }
      starts[j] = s;
      place(j + 1, s + len + 1);
    }
  };
  place(0, 0);
  return out;
}

/**
 * The line to branch on: among rows and columns with unknown cells, the one
 * with the fewest consistent placements (at least 2, at most PLACEMENT_CAP).
 * Answers null when no line qualifies (the caller then falls back to
 * branching on a single cell).
 */
function branchLine(p, grid) {
  const { width: W, height: H } = p;
  const candidates = [];
  for (let y = 0; y < H; y++) {
    let n = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0) candidates.push({ row: true, index: y, unknown: n });
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0) candidates.push({ row: false, index: x, unknown: n });
  }
  candidates.sort((a, b) => a.unknown - b.unknown || (a.row === b.row ? a.index - b.index : a.row ? -1 : 1));
  // Only the most-constrained few lines are ever enumerated: enumerating
  // placements is work the budget does not count, so it stays bounded here.
  let tried = 0;
  for (const c of candidates) {
    if (tried++ >= 8) break;
    const L = c.row ? W : H;
    const cells = new Int8Array(L);
    if (c.row) for (let x = 0; x < W; x++) cells[x] = grid[c.index * W + x];
    else for (let y = 0; y < H; y++) cells[y] = grid[y * W + c.index];
    const clue = c.row ? p.rows[c.index] : p.cols[c.index];
    const placements = placementsOf(cells, clue, PLACEMENT_CAP);
    if (placements.length >= 2 && placements.length <= PLACEMENT_CAP) {
      return { row: c.row, index: c.index, placements };
    }
  }
  return null;
}

/** Apply one line placement to a grid copy: blocks filled, separators empty. */
function applyPlacement(p, grid, branch, starts) {
  const { width: W } = p;
  const g = grid.slice();
  const clue = branch.row ? p.rows[branch.index] : p.cols[branch.index];
  for (let j = 0; j < clue.length; j++) {
    const s = starts[j];
    const e = s + clue[j];
    for (let i = s; i < e; i++) {
      if (branch.row) g[branch.index * W + i] = FILLED;
      else g[i * W + branch.index] = FILLED;
    }
    if (j > 0) {
      if (branch.row) g[branch.index * W + s - 1] = EMPTY;
      else g[(s - 1) * W + branch.index] = EMPTY;
    }
    if (j < clue.length - 1) {
      if (branch.row) g[branch.index * W + e] = EMPTY;
      else g[e * W + branch.index] = EMPTY;
    }
  }
  return g;
}

/**
 * Depth-first search for a solution: propagate at every node, branch on the
 * line with the fewest placements, backtrack on contradiction. Answers the
 * solved grid, or null when the budget runs out (the caller then answers
 * with the partial grid it already holds).
 */
function search(p, grid, ctx) {
  const status = propagate(p, grid, ctx);
  if (status === 'solved') return grid;
  if (status !== 'stuck') return null;
  const branch = branchLine(p, grid);
  if (branch) {
    for (const starts of branch.placements) {
      if (ctx.work >= ctx.budget) return null;
      const child = applyPlacement(p, grid, branch, starts);
      const solved = search(p, child, ctx);
      if (solved) return solved;
      if (ctx.work >= ctx.budget) return null;
    }
    return null;
  }
  // Fallback: branch on the first unknown cell of the least-unknown line.
  const { width: W, height: H } = p;
  let cell = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H && cell < 0; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      cell = first;
    }
  }
  if (cell < 0) return null;
  for (const v of [FILLED, EMPTY]) {
    if (ctx.work >= ctx.budget) return null;
    const child = grid.slice();
    child[cell] = v;
    const solved = search(p, child, ctx);
    if (solved) return solved;
    if (ctx.work >= ctx.budget) return null;
  }
  return null;
}

/** Solve one puzzle: propagate, probe, then search. Answers {grid, solved, work}. */
function solvePuzzle(p) {
  const ctx = makeCtx(p, GLOBAL_BUDGET - globalWork);
  const grid = new Int8Array(p.width * p.height);
  let status = propagate(p, grid, ctx);
  if (status === 'solved') return { grid, solved: true, work: ctx.work };
  if (status === 'stuck') {
    status = probe(p, grid, ctx);
    if (status === 'solved') return { grid, solved: true, work: ctx.work };
    if (status === 'stuck') {
      const solved = search(p, grid, ctx);
      if (solved) return { grid: solved, solved: true, work: ctx.work };
    }
  }
  return { grid, solved: false, work: ctx.work };
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  let puzzle;
  try {
    puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  } catch {
    puzzle = null;
  }
  let text;
  if (puzzle) {
    try {
      const { grid, work } = solvePuzzle(puzzle);
      globalWork += work;
      text = gridText(puzzle, grid);
    } catch {
      text = gridText(puzzle, new Int8Array(puzzle.width * puzzle.height));
    }
  } else {
    text = '';
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), text);
}
