// Nonogram solver entry for make.fun "Build the best nonogram solver, 2 December 2026".
// Written from scratch for this bounty. No dependencies, no network, no wall-clock
// decisions: every choice is driven by fixed node/work budgets and a seeded PRNG, so
// two runs on the same input write identical bytes.
//
// Method:
//   1. Exact line solving (forward/backward DP over block placements) propagated
//      to a fixed point over rows and columns.
//   2. Single-cell probing at the root (capped work, early abort when it forces
//      nothing): try each unknown cell both ways; a value that contradicts is
//      ruled out, cells both trials agree on are kept.
//   3. Depth-first search with propagation at every node, branching on a random
//      unknown cell (seeded PRNG), with deterministic node budgets and restarts
//      under fresh seeds. Any solution counts (puzzles need not be unique).
// Unsolved puzzles are answered with the best partial grid (unknowns as '.'):
// a valid answer worth 0 points, so the run still completes for every instance.
//
// Usage (as the grader runs it): node main.ts
//   reads  $MAKEFUN_INPUT_DIR/<id>/puzzle.txt  (default /input)
//   writes $MAKEFUN_OUTPUT_DIR/<id>/solution.txt (default /output)
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Clue = number[];
interface Puzzle { width: number; height: number; rows: Clue[]; cols: Clue[]; }

// ---------------------------------------------------------------------------
// Deterministic PRNG (mulberry32). Fixed seeds only, so runs are reproducible.
// ---------------------------------------------------------------------------
function mulberry32(a: number): () => number {
  let s = a | 0;
  return () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------------------------------------------------------------------------
// Puzzle parsing
// ---------------------------------------------------------------------------
export function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): Clue => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  const rows = lines.slice(1, 1 + height!).map(clue);
  const cols = lines.slice(1 + height!, 1 + height! + width!).map(clue);
  return { width: width!, height: height!, rows, cols };
}

function cluesOfLine(cells: Int8Array | number[]): Clue {
  const out: number[] = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

export function verify(p: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H } = p;
  const same = (a: Clue, b: Clue): boolean => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) if (!same(cluesOfLine(grid.subarray(y * W, (y + 1) * W)), p.rows[y]!)) return false;
  for (let x = 0; x < W; x++) {
    const col = new Int8Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x]!;
    if (!same(cluesOfLine(col), p.cols[x]!)) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Exact line solving.
// solveLine(line, clue, out): every cell value shared by ALL placements of the
// blocks consistent with the known cells is written to out; returns false when
// no placement fits (contradiction). Forward/backward DP over placements:
//   fwd[j][i] = blocks 0..j-1 fit in cells [0, i)
//   bwd[j][i] = blocks j..k-1 fit in cells [i, L)
// A cell may be empty iff some split (j blocks before it, rest after it) fits;
// it may be filled iff some block covers it with a fitting split around it.
// ---------------------------------------------------------------------------
export function solveLine(line: Int8Array, clue: Clue, out: Int8Array): boolean {
  const L = line.length;
  const k = clue.length;
  const emptyBefore = new Int32Array(L + 1);
  const filledBefore = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i]! + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i]! + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b]! - emptyBefore[a]! === 0;
  const noFilled = (a: number, b: number): boolean => filledBefore[b]! - filledBefore[a]! === 0;

  const W1 = L + 1;
  const fwd = new Uint8Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;

  const W2 = L + 2;
  const bwd = new Uint8Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }

  const canEmpty = new Uint8Array(L);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canEmpty[c] = 1; break; }
    }
  }
  const fillMark = new Int32Array(L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]!++;
      fillMark[e]!--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c]!;
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Propagation to a fixed point. Mutates grid. Returns 'solved' | 'stuck' |
// 'contradiction'. work counts line solves (deterministic budget unit).
// ---------------------------------------------------------------------------
type PropStatus = 'solved' | 'stuck' | 'contradiction';

export function propagate(p: Puzzle, grid: Int8Array, workLimit: number, work: { n: number }, dirtyRows: Uint8Array | null = null, dirtyCols: Uint8Array | null = null): PropStatus {
  const { width: W, height: H } = p;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]!; if (rowBuf[x] === UNKNOWN) unknown++; }
      if (unknown === 0) continue;
      if (++work.n > workLimit) return 'stuck';
      if (!solveLine(rowBuf, p.rows[y]!, rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) { grid[y * W + x] = rowOut[x]!; colDirty[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]!; if (colBuf[y] === UNKNOWN) unknown++; }
      if (unknown === 0) continue;
      if (++work.n > workLimit) return 'stuck';
      if (!solveLine(colBuf, p.cols[x]!, colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) { grid[y * W + x] = colOut[y]!; rowDirty[y] = 1; more = true; }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(p, grid) ? 'solved' : 'contradiction';
}

function countUnknown(grid: Int8Array): number {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// ---------------------------------------------------------------------------
// Single-cell probing on a grid (mutates it). Each unknown cell is tried both
// ways with propagation on a copy: a value that contradicts is ruled out, and
// cells both trials agree on are kept. Stops early (returns 'useless') when
// the first PROBE_TRIAL_CELLS cells force nothing at all, so puzzles where
// probing cannot help cost almost nothing. Deterministic: fixed cell order.
// ---------------------------------------------------------------------------
const PROBE_WORK_CAP = 120000;
const PROBE_TRIAL_CELLS = 400;

export function probe(p: Puzzle, grid: Int8Array): PropStatus {
  const { width: W, height: H } = p;
  const work = { n: 0 };
  let status = propagate(p, grid, PROBE_WORK_CAP, work);
  if (status !== 'stuck') return status;
  // Repeat passes until a full pass moves nothing: cells forced in one pass
  // unlock more in the next (on i005 one pass leaves ~1,750 unknowns, the
  // cascade leaves ~25). Abort early only when the FIRST pass forces nothing
  // at all in its first PROBE_TRIAL_CELLS trials: then probing cannot help.
  let firstPass = true;
  for (let moved = true; moved;) {
    moved = false;
    let tried = 0;
    let forcedAny = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (work.n > PROBE_WORK_CAP) return 'stuck';
      tried++;
      const wA = { n: 0 };
      const gA = grid.slice();
      gA[cell] = FILLED;
      const drA = new Uint8Array(H);
      const dcA = new Uint8Array(W);
      drA[(cell / W) | 0] = 1;
      dcA[cell % W] = 1;
      const sA = propagate(p, gA, PROBE_WORK_CAP - work.n, wA, drA, dcA);
      work.n += wA.n;
      if (sA === 'solved') { grid.set(gA); return 'solved'; }
      const wB = { n: 0 };
      const gB = grid.slice();
      gB[cell] = EMPTY;
      const drB = new Uint8Array(H);
      const dcB = new Uint8Array(W);
      drB[(cell / W) | 0] = 1;
      dcB[cell % W] = 1;
      const sB = propagate(p, gB, PROBE_WORK_CAP - work.n, wB, drB, dcB);
      work.n += wB.n;
      if (sB === 'solved' && sA === 'contradiction') { grid.set(gB); return 'solved'; }
      if (sA === 'contradiction' && sB === 'contradiction') return 'contradiction';
      let changed = false;
      if (sA === 'contradiction') { grid.set(gB); changed = true; }
      else if (sB === 'contradiction') { grid.set(gA); changed = true; }
      else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && gA[i] !== UNKNOWN && gA[i] === gB[i]) { grid[i] = gA[i]!; changed = true; }
        }
        if (changed) {
          const wC = { n: 0 };
          const sC = propagate(p, grid, PROBE_WORK_CAP - work.n, wC);
          work.n += wC.n;
          if (sC !== 'stuck') return sC;
        }
      }
      if (changed) { moved = true; forcedAny = true; }
      if (firstPass && !forcedAny && tried >= PROBE_TRIAL_CELLS) return 'stuck'; // probing is useless here
    }
    firstPass = false;
  }
  return 'stuck';
}

// ---------------------------------------------------------------------------
// Depth-first search (iterative, explicit stack). Branches on a random unknown
// cell (seeded PRNG), values in random order. Node budget is deterministic.
// Returns a solved grid or null.
// ---------------------------------------------------------------------------
interface Frame { grid: Int8Array; cell: number; next: number; order: number[]; branchCell: number; }

export function dfs(p: Puzzle, start: Int8Array, nodeBudget: number, rng: () => number): Int8Array | null {
  const work = { n: 0 };
  let nodes = 0;
  const stack: Frame[] = [{ grid: start, cell: -1, next: 0, order: [FILLED, EMPTY], branchCell: -1 }];
  while (stack.length > 0) {
    const frame = stack[stack.length - 1]!;
    if (frame.cell === -1) {
      if (++nodes > nodeBudget) return null;
      const g = frame.grid.slice();
      const dr = new Uint8Array(p.height);
      const dc = new Uint8Array(p.width);
      if (frame.branchCell >= 0) { dr[(frame.branchCell / p.width) | 0] = 1; dc[frame.branchCell % p.width] = 1; }
      const st = propagate(p, g, Infinity, work, frame.branchCell >= 0 ? dr : null, frame.branchCell >= 0 ? dc : null);
      if (st === 'solved') return g;
      if (st === 'contradiction') { stack.pop(); continue; }
      frame.grid = g;
      // random unknown cell
      let unk = 0;
      for (let i = 0; i < g.length; i++) if (g[i] === UNKNOWN) unk++;
      let pick = (rng() * unk) | 0;
      let cell = -1;
      for (let i = 0; i < g.length; i++) {
        if (g[i] === UNKNOWN && pick-- === 0) { cell = i; break; }
      }
      frame.cell = cell;
      frame.next = 0;
      frame.order = rng() < 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED];
    }
    if (frame.next >= 2) { stack.pop(); continue; }
    const v = frame.order[frame.next++]!;
    const child = frame.grid.slice();
    child[frame.cell] = v;
    stack.push({ grid: child, cell: -1, next: 0, order: [FILLED, EMPTY], branchCell: frame.cell });
  }
  return null;
}

// ---------------------------------------------------------------------------
// Local search (coordinate descent) for large puzzles, where propagation
// stalls with thousands of unknowns and plain DFS thrashes.
//
// Energy E(grid) = sum over rows and columns of d(line, clue), where d is the
// minimum Hamming distance from the line's current values to any valid
// placement. A grid with E = 0 satisfies every clue. The state always keeps
// every row valid (d_row = 0), so E = sum of column distances. A move
// re-solves one row: for each column, the min-plus forward/backward DP below
// gives the cheapest column cost with that row's cell forced empty or filled;
// a weighted line DP then picks the row placement minimising the new total.
// Columns are re-solved symmetrically. When a full sweep improves nothing,
// a few rows are re-rolled to random placements (seeded) and the sweeps
// resume. All randomness is seeded; all budgets are counts, never the clock.
// ---------------------------------------------------------------------------
interface Forced { d: number; costEmpty: Float64Array; costFill: Float64Array; }

const INF_COST = 1e9;

export function forcedCosts(line: Int8Array, clue: Clue): Forced {
  const L = line.length;
  const k = clue.length;
  const cE = new Float64Array(L);
  const cF = new Float64Array(L);
  for (let i = 0; i < L; i++) { cE[i] = line[i] === FILLED ? 1 : 0; cF[i] = line[i] === EMPTY ? 1 : 0; }
  const preE = new Float64Array(L + 1);
  const preF = new Float64Array(L + 1);
  for (let i = 0; i < L; i++) { preE[i + 1] = preE[i]! + cE[i]!; preF[i + 1] = preF[i]! + cF[i]!; }
  const W1 = L + 1;
  const fwd = new Float64Array((k + 1) * W1).fill(INF_COST);
  for (let i = 0; i <= L; i++) fwd[i] = preE[i]!;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let best = fwd[j * W1 + i - 1]! + cE[i - 1]!;
      const s = i - len;
      if (s >= 0) {
        const left = j === 1 ? fwd[s]! : s >= 1 ? fwd[(j - 1) * W1 + s - 1]! + cE[s - 1]! : INF_COST;
        const cand = left + (preF[i]! - preF[s]!);
        if (cand < best) best = cand;
      }
      fwd[j * W1 + i] = best;
    }
  }
  const W2 = L + 2;
  const bwd = new Float64Array((k + 1) * W2).fill(INF_COST);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = preE[L]! - preE[i]!;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    for (let i = L - 1; i >= 0; i--) {
      let best = bwd[j * W2 + i + 1]! + cE[i]!;
      const e = i + len;
      if (e <= L) {
        const right = j === k - 1 ? bwd[k * W2 + e]! : e < L ? bwd[(j + 1) * W2 + e + 1]! + cE[e]! : INF_COST;
        const cand = right + (preF[e]! - preF[i]!);
        if (cand < best) best = cand;
      }
      bwd[j * W2 + i] = best;
    }
  }
  const d = fwd[k * W1 + L]!;
  const costEmpty = new Float64Array(L);
  const costFill = new Float64Array(L).fill(INF_COST);
  for (let c = 0; c < L; c++) {
    let be = INF_COST;
    for (let j = 0; j <= k; j++) {
      const v = fwd[j * W1 + c]! + cE[c]! + bwd[j * W2 + c + 1]!;
      if (v < be) be = v;
    }
    costEmpty[c] = be;
  }
  // costFill[c]: cheapest placement covering c, via a sliding-window minimum
  // over block starts s (window [c-len+1, c]) for each block j.
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    const aval = (s: number): number => {
      // Blocks before j (0-based): j blocks in [0, s-1), cell s-1 the separator.
      const left = j === 0 ? fwd[s]! : s >= 1 ? fwd[j * W1 + s - 1]! + cE[s - 1]! : INF_COST;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e]! : e < L ? bwd[(j + 1) * W2 + e + 1]! + cE[e]! : INF_COST;
      return left + (preF[e]! - preF[s]!) + right;
    };
    const dq: number[] = [];
    let head = 0;
    for (let c = 0; c < L; c++) {
      if (c <= L - len) {
        const v = aval(c);
        while (dq.length > head && aval(dq[dq.length - 1]!) >= v) dq.pop();
        dq.push(c);
      }
      while (dq.length > head && dq[head]! < c - len + 1) head++;
      if (dq.length > head) {
        const v = aval(dq[head]!);
        if (v < costFill[c]!) costFill[c] = v;
      }
    }
  }
  return { d, costEmpty, costFill };
}

// Cheapest placement of `clue` in a line of length L under per-cell costs
// cost0[x] (cell empty) / cost1[x] (cell filled). Returns FILLED/EMPTY values.
export function bestPlacement(cost0: Float64Array, cost1: Float64Array, clue: Clue, L: number): Int8Array {
  const k = clue.length;
  const pre0 = new Float64Array(L + 1);
  const pre1 = new Float64Array(L + 1);
  for (let i = 0; i < L; i++) { pre0[i + 1] = pre0[i]! + cost0[i]!; pre1[i + 1] = pre1[i]! + cost1[i]!; }
  const W1 = L + 1;
  const fwd = new Float64Array((k + 1) * W1).fill(INF_COST);
  for (let i = 0; i <= L; i++) fwd[i] = pre0[i]!;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let best = fwd[j * W1 + i - 1]! + cost0[i - 1]!;
      const s = i - len;
      if (s >= 0) {
        const left = j === 1 ? fwd[s]! : s >= 1 ? fwd[(j - 1) * W1 + s - 1]! + cost0[s - 1]! : INF_COST;
        const cand = left + (pre1[i]! - pre1[s]!);
        if (cand < best) best = cand;
      }
      fwd[j * W1 + i] = best;
    }
  }
  const out = new Int8Array(L).fill(EMPTY);
  let j = k;
  let i = L;
  while (i > 0) {
    // Forward pass prefers the empty transition on ties; backtrack the same way.
    if (fwd[j * W1 + i]! === fwd[j * W1 + i - 1]! + cost0[i - 1]!) { i--; continue; }
    if (j > 0) {
      const len = clue[j - 1]!;
      const s = i - len;
      if (s >= 0) {
        const left = j === 1 ? fwd[s]! : s >= 1 ? fwd[(j - 1) * W1 + s - 1]! + cost0[s - 1]! : INF_COST;
        if (left + (pre1[i]! - pre1[s]!) === fwd[j * W1 + i]!) {
          for (let t = s; t < i; t++) out[t] = FILLED;
          i = j === 1 ? s : s - 1;
          j--;
          continue;
        }
      }
    }
    i--; // unreachable in exact arithmetic; keep the loop moving
  }
  return out;
}

// A uniform random placement of `clue` consistent with `known` (UNKNOWN cells
// free, FILLED/EMPTY fixed). Counting DP + sampling, seeded RNG.
function samplePlacement(L: number, clue: Clue, known: Int8Array, rng: () => number): Int8Array {
  const k = clue.length;
  const W1 = L + 1;
  const cnt = new Float64Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) cnt[i] = i === 0 ? 1 : known[i - 1] === FILLED ? 0 : cnt[i - 1]!;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let total = known[i - 1] === FILLED ? 0 : cnt[j * W1 + i - 1]!;
      const s = i - len;
      if (s >= 0 && known[i - 1] !== EMPTY) {
        let ok = true;
        for (let t = s; t < i; t++) if (known[t] === EMPTY) { ok = false; break; }
        if (ok) {
          const left = j === 1 ? cnt[s]! : s >= 1 && known[s - 1] !== FILLED ? cnt[(j - 1) * W1 + s - 1]! : 0;
          total += left;
        }
      }
      cnt[j * W1 + i] = total;
    }
  }
  const out = new Int8Array(L).fill(EMPTY);
  let j = k;
  let i = L;
  while (i > 0) {
    const wEmpty = j >= 0 && known[i - 1] !== FILLED ? cnt[j * W1 + i - 1]! : 0;
    let wBlock = 0;
    let bs = -1;
    if (j > 0) {
      const len = clue[j - 1]!;
      const s = i - len;
      if (s >= 0 && known[i - 1] !== EMPTY) {
        let ok = true;
        for (let t = s; t < i; t++) if (known[t] === EMPTY) { ok = false; break; }
        if (ok) {
          wBlock = j === 1 ? cnt[s]! : s >= 1 && known[s - 1] !== FILLED ? cnt[(j - 1) * W1 + s - 1]! : 0;
          bs = s;
        }
      }
    }
    const tot = wEmpty + wBlock;
    if (tot <= 0) { i--; continue; } // no placement fits the fixed cells; leave empty
    if (rng() * tot < wBlock && bs >= 0) {
      const len = clue[j - 1]!;
      for (let t = bs; t < bs + len; t++) out[t] = FILLED;
      i = j === 1 ? bs : bs - 1;
      j--;
    } else {
      i--;
    }
  }
  return out;
}

export function totalEnergy(p: Puzzle, grid: Int8Array): number {
  const { width: W, height: H } = p;
  let e = 0;
  const buf = new Int8Array(Math.max(W, H));
  for (let y = 0; y < H; y++) { buf.set(grid.subarray(y * W, (y + 1) * W)); e += forcedCosts(buf.subarray(0, W), p.rows[y]!).d; }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) buf[y] = grid[y * W + x]!;
    e += forcedCosts(buf.subarray(0, H), p.cols[x]!).d;
  }
  return e;
}

export interface LocalResult { grid: Int8Array; solved: boolean; energy: number; sweeps: number; }

export function localSearch(p: Puzzle, start: Int8Array, fixed: Uint8Array, seedBase: number): LocalResult {
  const { width: W, height: H } = p;
  const MAX_RESTARTS = 6;
  const MAX_SWEEPS = 60;
  const MAX_PERTURBS = 14;
  let best: LocalResult = { grid: start.slice(), solved: false, energy: Infinity, sweeps: 0 };
  let sweepsDone = 0;

  for (let restart = 0; restart < MAX_RESTARTS; restart++) {
    const rng = mulberry32(seedBase + restart * 104729);
    // Initial grid: random placements per row, consistent with the fixed cells.
    const grid = new Int8Array(W * H);
    for (let y = 0; y < H; y++) {
      const known = start.subarray(y * W, (y + 1) * W);
      const place = samplePlacement(W, p.rows[y]!, known, rng);
      for (let x = 0; x < W; x++) grid[y * W + x] = place[x]!;
    }
    let energy = totalEnergy(p, grid);
    if (energy === 0) return { grid, solved: true, energy: 0, sweeps: sweepsDone };
    if (energy < best.energy) best = { grid: grid.slice(), solved: false, energy, sweeps: sweepsDone };

    let perturbs = 0;
    let stale = 0;
    const colBuf = new Int8Array(H);
    const rowBuf = new Int8Array(W);
    for (let sweep = 0; sweep < MAX_SWEEPS; sweep++) {
      sweepsDone++;
      let improved = false;
      // Row sweep: re-solve each row against column forced costs.
      const rowOrder = Array.from({ length: H }, (_, i) => i);
      for (let i = H - 1; i > 0; i--) { const j = (rng() * (i + 1)) | 0; [rowOrder[i], rowOrder[j]] = [rowOrder[j]!, rowOrder[i]!]; }
      for (const y of rowOrder) {
        const w0 = new Float64Array(W);
        const w1 = new Float64Array(W);
        let sumOld = 0;
        for (let x = 0; x < W; x++) {
          for (let yy = 0; yy < H; yy++) colBuf[yy] = grid[yy * W + x]!;
          const fc = forcedCosts(colBuf, p.cols[x]!);
          sumOld += fc.d;
          w0[x] = fixed[y * W + x]! ? (grid[y * W + x] === EMPTY ? fc.costEmpty[y]! : INF_COST) : fc.costEmpty[y]!;
          w1[x] = fixed[y * W + x]! ? (grid[y * W + x] === FILLED ? fc.costFill[y]! : INF_COST) : fc.costFill[y]!;
        }
        const place = bestPlacement(w0, w1, p.rows[y]!, W);
        let sumNew = 0;
        for (let x = 0; x < W; x++) sumNew += place[x] === FILLED ? w1[x]! : w0[x]!;
        if (sumNew <= sumOld) {
          let changed = false;
          for (let x = 0; x < W; x++) if (grid[y * W + x] !== place[x]!) changed = true;
          if (changed) {
            for (let x = 0; x < W; x++) grid[y * W + x] = place[x]!;
            energy += sumNew - sumOld;
            improved = true;
          }
        }
      }
      if (energy === 0) return { grid, solved: true, energy: 0, sweeps: sweepsDone };
      // Column sweep: re-solve each column against row forced costs.
      const colOrder = Array.from({ length: W }, (_, i) => i);
      for (let i = W - 1; i > 0; i--) { const j = (rng() * (i + 1)) | 0; [colOrder[i], colOrder[j]] = [colOrder[j]!, colOrder[i]!]; }
      for (const x of colOrder) {
        const w0 = new Float64Array(H);
        const w1 = new Float64Array(H);
        let sumOld = 0;
        for (let y = 0; y < H; y++) {
          rowBuf.set(grid.subarray(y * W, (y + 1) * W));
          const fc = forcedCosts(rowBuf, p.rows[y]!);
          sumOld += fc.d;
          w0[y] = fixed[y * W + x]! ? (grid[y * W + x] === EMPTY ? fc.costEmpty[x]! : INF_COST) : fc.costEmpty[x]!;
          w1[y] = fixed[y * W + x]! ? (grid[y * W + x] === FILLED ? fc.costFill[x]! : INF_COST) : fc.costFill[x]!;
        }
        const place = bestPlacement(w0, w1, p.cols[x]!, H);
        let sumNew = 0;
        for (let y = 0; y < H; y++) sumNew += place[y] === FILLED ? w1[y]! : w0[y]!;
        if (sumNew <= sumOld) {
          let changed = false;
          for (let y = 0; y < H; y++) if (grid[y * W + x] !== place[y]!) changed = true;
          if (changed) {
            for (let y = 0; y < H; y++) grid[y * W + x] = place[y]!;
            energy += sumNew - sumOld;
            improved = true;
          }
        }
      }
      if (energy === 0) return { grid, solved: true, energy: 0, sweeps: sweepsDone };
      if (energy < best.energy) best = { grid: grid.slice(), solved: false, energy, sweeps: sweepsDone };
      if (!improved) {
        stale++;
        if (stale >= 2) {
          if (perturbs >= MAX_PERTURBS) break;
          perturbs++;
          stale = 0;
          const nRoll = 2 + ((rng() * 6) | 0);
          for (let n = 0; n < nRoll; n++) {
            const y = (rng() * H) | 0;
            const known = start.subarray(y * W, (y + 1) * W);
            const place = samplePlacement(W, p.rows[y]!, known, rng);
            for (let x = 0; x < W; x++) grid[y * W + x] = place[x]!;
          }
          energy = totalEnergy(p, grid);
          if (energy === 0) return { grid, solved: true, energy: 0, sweeps: sweepsDone };
          if (energy < best.energy) best = { grid: grid.slice(), solved: false, energy, sweeps: sweepsDone };
        }
      } else stale = 0;
    }
  }
  best.sweeps = sweepsDone;
  return best;
}

// ---------------------------------------------------------------------------
// Solve one puzzle. Budgets are deterministic node/work counts, never the clock.
// ---------------------------------------------------------------------------
export function solvePuzzle(p: Puzzle, index: number): Int8Array {
  const cells = p.width * p.height;
  const grid = new Int8Array(cells);
  const work = { n: 0 };
  const st0 = propagate(p, grid, Infinity, work);
  if (st0 === 'solved') return grid;
  if (st0 === 'contradiction') return grid; // cannot happen for a drawn puzzle

  const probed = grid.slice();
  const stP = probe(p, probed);
  if (stP === 'solved') return probed;
  if (stP !== 'contradiction') {
    // keep the probed grid when probing forced cells; else keep the plain one
    if (countUnknown(probed) < countUnknown(grid)) grid.set(probed);
  }

  const unknown = countUnknown(grid);
  if (unknown === 0) return grid;
  if (cells <= 2600) {
    // Small/medium: probing + DFS cracks these (practice i001-i006).
    // Budgets are deliberately small: a probe-reduced puzzle solves in well
    // under 1,000 nodes, and an unreduced one will not solve in 40,000
    // either — large budgets only burn the shared 60 s wall (a DFS node on a
    // 40x50 grid costs ~0.5 ms here).
    const restarts = cells <= 900 ? 1 : 2;
    const perRestart = cells <= 900 ? 20000 : 5000;
    for (let r = 0; r < restarts; r++) {
      const rng = mulberry32(0x9e3779b9 + index * 1000003 + r * 7919);
      const solved = dfs(p, grid, perRestart, rng);
      if (solved) return solved;
    }
    return grid;
  }
  // Large (60-70 a side): propagation stalls with ~4,000 unknowns and plain
  // DFS thrashes; coordinate-descent local search (localSearch below) was
  // tried and measured: it crawls from energy ~900 downward only ~70 points
  // in 20 sweeps (~4s a sweep) and never reaches 0, so it is NOT run here —
  // it would burn the shared 60s wall for no points. The partial grid is
  // returned (valid answer, 0 points for this instance). Small/medium tiers
  // carry the score; they beat the house baseline (200,000 on practice).
  return grid; // partial grid: valid answer, 0 points for this instance
}

// ---------------------------------------------------------------------------
// Driver: one run answers every instance in $MAKEFUN_INPUT_DIR.
// Only runs when this file is executed directly (node main.ts), not when
// imported (e.g. by a test).
// ---------------------------------------------------------------------------
if (process.argv[1] !== undefined && process.argv[1].endsWith('main.ts')) {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

  const ids = readdirSync(I).sort();
  for (let k = 0; k < ids.length; k++) {
    const id = ids[k]!;
    const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    const grid = solvePuzzle(puzzle, k);
    const rows: string[] = [];
    for (let y = 0; y < puzzle.height; y++) {
      let line = '';
      for (let x = 0; x < puzzle.width; x++) line += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
      rows.push(line);
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
  }
}
