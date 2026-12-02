// Nonogram solver: exact line solving (DP over block placements) with
// constraint propagation, probing, and deterministic backtracking search
// that branches on whole-line placements when a line has few of them, and
// on a probed cell otherwise. No clock reads, no network, no environment
// input as a source of variation: the same input always yields the same
// bytes.
//
// Input:  /input/i001..i010/puzzle.txt  ("W H", then H row clues, then W
// column clues; an empty clue is "0").
// Output: /output/<id>/solution.txt, one line per row, '#' filled, '.'
// empty, newline after each line.
//
// Cell states: 0 = unknown, 1 = filled, 2 = empty.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Work budget per puzzle, counted in search nodes (never in wall time,
// so two executions always write identical bytes).
const NODE_BUDGET_SMALL = 2000;   // max side < 35
const NODE_BUDGET_LARGE = 100;    // max side >= 35 (search is futile there; give up fast)
const COUNT_CAP = 4096;           // placement counts above this are "many"
const ENUM_LIMIT = 512;           // enumerate a line's placements only up to this

// ---------------------------------------------------------------------------
// Line solver. Scratch buffers are allocated once per puzzle and reused,
// so a call allocates nothing. Returns { ok, count, forced } where forced
// is a scratch Int8Array valid until the next lineSolve call.
// ---------------------------------------------------------------------------
function makeLineSolver(maxN, maxK) {
  const stride = maxK + 1;
  const pref = new Uint8Array((maxN + 1) * stride);
  const suff = new Uint8Array((maxN + 1) * stride);
  const cnt = new Float64Array((maxN + 1) * stride);
  const notEmpty = new Int16Array(maxN + 1);
  const good = new Uint8Array(maxN + 1);
  const goodPref = new Int32Array(maxN + 2);
  const forced = new Int8Array(maxN);
  const canFill = new Uint8Array(maxN);
  const cntPref = new Float64Array((maxN + 1) * stride);
  const cntSuff = new Float64Array((maxN + 1) * stride);
  const prob = new Float64Array(maxN);
  const PROB_CAP = 1e12;

  // Shared forced-cell computation from pref/suff. Returns the result
  // object; count/logCount/prob filled in by the caller when known.
  function finish(cells, clue, n, k, st, blockFits, count, logCount) {
    for (let c = 0; c < n; c++) { forced[c] = 0; canFill[c] = 0; }
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= n; s++) good[s] = 0;
      for (let s = 0; s + len <= n; s++) {
        if (!blockFits(s, s + len)) continue;
        if (s > 0 && cells[s - 1] === 1) continue;
        const pi = s === 0 ? 0 : s - 1;
        if (!pref[pi * st + j]) continue;
        const e = s + len;
        if (j === k - 1) {
          if (suff[e * st + k]) good[s] = 1;
        } else if (e < n && cells[e] !== 1 && suff[(e + 1) * st + j + 1]) {
          good[s] = 1;
        }
      }
      goodPref[0] = 0;
      for (let s = 0; s <= n; s++) goodPref[s + 1] = goodPref[s] + (good[s] || 0);
      for (let c = 0; c < n; c++) {
        if (canFill[c]) continue;
        const lo = Math.max(0, c - len + 1);
        const hi = Math.min(c, n - len);
        if (hi >= lo && goodPref[hi + 1] - goodPref[lo] > 0) canFill[c] = 1;
      }
    }
    for (let c = 0; c < n; c++) {
      if (cells[c] !== 0) continue;
      let canEmpty = false;
      for (let j = 0; j <= k; j++) {
        if (pref[c * st + j] && suff[(c + 1) * st + j]) { canEmpty = true; break; }
      }
      if (canFill[c] && !canEmpty) forced[c] = 1;
      else if (canEmpty && !canFill[c]) forced[c] = 2;
    }
    return { ok: true, count, forced, prob, logCount };
  }

  // mode 0: forced cells only; mode 1: + placement count;
  // mode 2: + per-cell fill probabilities and log-count.
  function solve(cells, clue, mode) {
    const n = cells.length;
    const k = clue.length;
    const st = k + 1;
    for (let i = 0; i < n; i++) {
      notEmpty[i + 1] = notEmpty[i] + (cells[i] === 2 ? 1 : 0);
    }
    const blockFits = (s, e) => notEmpty[e] - notEmpty[s] === 0;
    // pref[i][j]: first j blocks fit in cells [0, i).
    for (let i = 0; i <= n; i++) for (let j = 0; j <= k; j++) pref[i * st + j] = 0;
    pref[0] = 1;
    for (let i = 1; i <= n; i++) {
      pref[i * st] = cells[i - 1] !== 1 && pref[(i - 1) * st] ? 1 : 0;
    }
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      for (let i = 1; i <= n; i++) {
        let ok = 0;
        if (cells[i - 1] !== 1 && pref[(i - 1) * st + j]) ok = 1;
        if (!ok && i >= len) {
          const s = i - len;
          if (blockFits(s, i) && (s === 0 || cells[s - 1] !== 1)) {
            const pi = s === 0 ? 0 : s - 1;
            if (pref[pi * st + j - 1]) ok = 1;
          }
        }
        pref[i * st + j] = ok;
      }
    }
    if (!pref[n * st + k]) return { ok: false };
    // suff[i][j]: blocks j..k-1 fit in cells [i, n).
    for (let i = 0; i <= n; i++) for (let j = 0; j <= k; j++) suff[i * st + j] = 0;
    suff[n * st + k] = 1;
    for (let i = n - 1; i >= 0; i--) {
      suff[i * st + k] = cells[i] !== 1 && suff[(i + 1) * st + k] ? 1 : 0;
    }
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      for (let i = n - 1; i >= 0; i--) {
        let ok = 0;
        if (cells[i] !== 1 && suff[(i + 1) * st + j]) ok = 1;
        if (!ok && i + len <= n && blockFits(i, i + len)) {
          if (j === k - 1) {
            if (suff[(i + len) * st + k]) ok = 1;
          } else if (i + len < n && cells[i + len] !== 1 && suff[(i + len + 1) * st + j + 1]) {
            ok = 1;
          }
        }
        suff[i * st + j] = ok;
      }
    }
    if (mode === 0) return finish(cells, clue, n, k, st, blockFits, 0, 0);
    // Placement count (capped at COUNT_CAP).
    for (let i = 0; i <= n; i++) for (let j = 0; j <= k; j++) cnt[i * st + j] = 0;
    cnt[0] = 1;
    for (let i = 1; i <= n; i++) {
      cnt[i * st] = cells[i - 1] !== 1 ? cnt[(i - 1) * st] : 0;
    }
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      for (let i = 1; i <= n; i++) {
        let c = 0;
        if (cells[i - 1] !== 1) c += cnt[(i - 1) * st + j];
        if (i >= len) {
          const s2 = i - len;
          if (blockFits(s2, i) && (s2 === 0 || cells[s2 - 1] !== 1)) {
            const pi = s2 === 0 ? 0 : s2 - 1;
            c += cnt[pi * st + j - 1];
          }
        }
        cnt[i * st + j] = c > COUNT_CAP ? COUNT_CAP : c;
      }
    }
    const count = cnt[n * st + k];
    if (mode === 1) return finish(cells, clue, n, k, st, blockFits, count, 0);
    // Forward/backward placement counts (capped) for per-cell fill
    // probabilities, used to pick branch cells and order placements.
    for (let i = 0; i <= n; i++) for (let j = 0; j <= k; j++) cntPref[i * st + j] = 0;
    cntPref[0] = 1;
    for (let i = 1; i <= n; i++) {
      cntPref[i * st] = cells[i - 1] !== 1 ? cntPref[(i - 1) * st] : 0;
    }
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      for (let i = 1; i <= n; i++) {
        let c = 0;
        if (cells[i - 1] !== 1) c += cntPref[(i - 1) * st + j];
        if (i >= len) {
          const s2 = i - len;
          if (blockFits(s2, i) && (s2 === 0 || cells[s2 - 1] !== 1)) {
            const pi = s2 === 0 ? 0 : s2 - 1;
            c += cntPref[pi * st + j - 1];
          }
        }
        cntPref[i * st + j] = c > PROB_CAP ? PROB_CAP : c;
      }
    }
    for (let i = 0; i <= n; i++) for (let j = 0; j <= k; j++) cntSuff[i * st + j] = 0;
    cntSuff[n * st + k] = 1;
    for (let i = n - 1; i >= 0; i--) {
      cntSuff[i * st + k] = cells[i] !== 1 && cntSuff[(i + 1) * st + k] ? 1 : 0;
    }
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      for (let i = n - 1; i >= 0; i--) {
        let c = 0;
        if (cells[i] !== 1) c += cntSuff[(i + 1) * st + j];
        if (i + len <= n && blockFits(i, i + len)) {
          if (j === k - 1) {
            if (suff[(i + len) * st + k]) c += 1;
          } else if (i + len < n && cells[i + len] !== 1) {
            c += cntSuff[(i + len + 1) * st + j + 1];
          }
        }
        cntSuff[i * st + j] = c > PROB_CAP ? PROB_CAP : c;
      }
    }
    for (let c = 0; c < n; c++) prob[c] = 0.5;
    const totalProb = cntPref[n * st + k];
    const logCount = Math.log(totalProb + 1);
    if (totalProb > 0) {
      for (let c = 0; c < n; c++) {
        if (cells[c] !== 0) continue;
        let filled = 0;
        for (let j = 0; j < k; j++) {
          const len = clue[j];
          for (let s = Math.max(0, c - len + 1); s <= Math.min(c, n - len); s++) {
            if (!blockFits(s, s + len)) continue;
            if (s > 0 && cells[s - 1] === 1) continue;
            const pi = s === 0 ? 0 : s - 1;
            const before = cntPref[pi * st + j];
            if (!before) continue;
            const e = s + len;
            let after = 0;
            if (j === k - 1) after = suff[e * st + k] ? 1 : 0;
            else if (e < n && cells[e] !== 1) after = cntSuff[(e + 1) * st + j + 1];
            filled += before * after;
            if (filled > PROB_CAP) filled = PROB_CAP;
          }
        }
        prob[c] = Math.min(1, Math.max(0, filled / totalProb));
      }
    }
    return finish(cells, clue, n, k, st, blockFits, count, logCount);
  }
  return { solve };
}

// Enumerate every placement of a line consistent with its current cells,
// in deterministic (leftmost-first) order. Caller guarantees count is small.
function enumeratePlacements(cells, clue) {
  const n = cells.length;
  const k = clue.length;
  const out = [];
  const cur = new Uint8Array(n);
  function rec(j, start) {
    if (j === k) {
      for (let c = start; c < n; c++) if (cells[c] === 1) return;
      out.push(cur.slice());
      return;
    }
    const len = clue[j];
    let rem = 0;
    for (let t = j + 1; t < k; t++) rem += clue[t] + 1;
    const lastStart = n - len - rem;
    for (let s = start; s <= lastStart; s++) {
      let ok = true;
      for (let c = start; c < s; c++) if (cells[c] === 1) { ok = false; break; }
      if (!ok) break;
      for (let c = s; c < s + len; c++) if (cells[c] === 2) { ok = false; break; }
      if (!ok) continue;
      // The cell right after a block must be empty (separator, or a
      // remaining cell after the last block): a known-filled cell there
      // makes this placement impossible.
      if (s + len < n && cells[s + len] === 1) continue;
      for (let c = s; c < s + len; c++) cur[c] = 1;
      rec(j + 1, s + len + 1);
      for (let c = s; c < s + len; c++) cur[c] = 0;
    }
  }
  rec(0, 0);
  return out;
}

// ---------------------------------------------------------------------------
// Puzzle solver
// ---------------------------------------------------------------------------
function solvePuzzle(width, height, rowClues, colClues) {
  const W = width, H = height;
  const N = W * H;
  const budget = Math.max(W, H) >= 35 ? NODE_BUDGET_LARGE : NODE_BUDGET_SMALL;
  let nodes = 0;
  let maxK = 0;
  for (const cl of rowClues) maxK = Math.max(maxK, cl.length);
  for (const cl of colClues) maxK = Math.max(maxK, cl.length);
  const ls = makeLineSolver(Math.max(W, H), maxK);
  const lineBuf = new Int8Array(Math.max(W, H));

  // Propagate on a grid (mutated in place). Returns 1 = solved,
  // 0 = stalled (not solved, no contradiction), -1 = contradiction.
  function propagate(grid) {
    const rowQ = new Uint8Array(H);
    const colQ = new Uint8Array(W);
    for (let r = 0; r < H; r++) rowQ[r] = 1;
    for (let c = 0; c < W; c++) colQ[c] = 1;
    for (;;) {
      let changed = false;
      for (let r = 0; r < H; r++) {
        if (!rowQ[r]) continue;
        rowQ[r] = 0;
        for (let c = 0; c < W; c++) lineBuf[c] = grid[r * W + c];
        const res = ls.solve(lineBuf.subarray(0, W), rowClues[r], 0);
        if (!res.ok) return -1;
        for (let c = 0; c < W; c++) {
          if (res.forced[c] && grid[r * W + c] === 0) {
            grid[r * W + c] = res.forced[c];
            colQ[c] = 1;
            changed = true;
          }
        }
      }
      for (let c = 0; c < W; c++) {
        if (!colQ[c]) continue;
        colQ[c] = 0;
        for (let r = 0; r < H; r++) lineBuf[r] = grid[r * W + c];
        const res = ls.solve(lineBuf.subarray(0, H), colClues[c], 0);
        if (!res.ok) return -1;
        for (let r = 0; r < H; r++) {
          if (res.forced[r] && grid[r * W + c] === 0) {
            grid[r * W + c] = res.forced[r];
            rowQ[r] = 1;
            changed = true;
          }
        }
      }
      if (!changed) break;
    }
    for (let i = 0; i < N; i++) if (grid[i] === 0) return 0;
    return 1;
  }

  function search(grid) {
    if (++nodes > budget) return null;
    const st = propagate(grid);
    if (st === -1) return null;
    if (st === 1) return grid;
    // Pick the line with the fewest placements (>1) among lines that
    // still have unknown cells.
    let bestCount = Infinity;
    let bestIsRow = true;
    let bestIdx = -1;
    let bestCells = null;
    let bestClue = null;
    let bestProb = null;
    for (let r = 0; r < H; r++) {
      let unknown = false;
      for (let c = 0; c < W; c++) {
        lineBuf[c] = grid[r * W + c];
        if (lineBuf[c] === 0) unknown = true;
      }
      if (!unknown) continue;
      const res = ls.solve(lineBuf.subarray(0, W), rowClues[r], 1);
      if (!res.ok) return null;
      if (res.count < bestCount) {
        bestCount = res.count; bestIsRow = true; bestIdx = r;
        bestCells = lineBuf.slice(0, W); bestClue = rowClues[r];
        if (bestCount <= 2) break;
      }
    }
    if (bestCount > 2) {
      for (let c = 0; c < W; c++) {
        let unknown = false;
        for (let r = 0; r < H; r++) {
          lineBuf[r] = grid[r * W + c];
          if (lineBuf[r] === 0) unknown = true;
        }
        if (!unknown) continue;
        const res = ls.solve(lineBuf.subarray(0, H), colClues[c], 1);
        if (!res.ok) return null;
        if (res.count < bestCount) {
          bestCount = res.count; bestIsRow = false; bestIdx = c;
          bestCells = lineBuf.slice(0, H); bestClue = colClues[c];
          if (bestCount <= 2) break;
        }
      }
    }
    if (bestIdx < 0) return null;
    bestProb = ls.solve(bestCells, bestClue, 2).prob.slice();
    if (bestCount <= ENUM_LIMIT) {
      const placements = enumeratePlacements(bestCells, bestClue);
      // Most probable placement first (log-likelihood under the line's
      // own per-cell fill probabilities); ties keep enumeration order.
      const scored = placements.map((p, idx) => {
        let sc = 0;
        for (let i = 0; i < p.length; i++) {
          const pr = Math.min(0.999, Math.max(0.001, bestProb[i]));
          sc += p[i] ? Math.log(pr) : Math.log(1 - pr);
        }
        return { p, sc, idx };
      });
      scored.sort((a, b) => (b.sc - a.sc) || (a.idx - b.idx));
      for (const { p } of scored) {
        const g2 = grid.slice();
        if (bestIsRow) {
          for (let c = 0; c < W; c++) g2[bestIdx * W + c] = p[c] ? 1 : 2;
        } else {
          for (let r = 0; r < H; r++) g2[r * W + bestIdx] = p[r] ? 1 : 2;
        }
        const sol = search(g2);
        if (sol) return sol;
        if (nodes > budget) return null;
      }
      return null;
    }
    // Many placements: branch on the unknown cell of this line whose
    // fill probability is closest to 1/2 (most balanced split), trying
    // the likelier value first.
    let branchCell = -1;
    let branchBalance = -1;
    let branchFirst = 1;
    for (let i = 0; i < bestCells.length; i++) {
      if (bestCells[i] !== 0) continue;
      const pr = bestProb[i];
      const bal = Math.min(pr, 1 - pr);
      if (bal > branchBalance) {
        branchBalance = bal; branchCell = i;
        branchFirst = pr >= 0.5 ? 1 : 2;
      }
    }
    if (branchCell < 0) return null;
    for (const val of [branchFirst, branchFirst === 1 ? 2 : 1]) {
      const g2 = grid.slice();
      if (bestIsRow) g2[bestIdx * W + branchCell] = val;
      else g2[branchCell * W + bestIdx] = val;
      const sol = search(g2);
      if (sol) return sol;
      if (nodes > budget) return null;
    }
    return null;
  }

  const grid = new Int8Array(N);
  const solved = search(grid);
  return solved || grid; // unsolved: best-effort grid (still valid format)
}

// ---------------------------------------------------------------------------
// Main: solve every instance in one run.
// ---------------------------------------------------------------------------
function parsePuzzle(text) {
  const lines = text.split('\n').filter((l) => l.length > 0);
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (s) => (s === '0' ? [] : s.split(' ').map(Number));
  const rows = [];
  const cols = [];
  for (let r = 0; r < height; r++) rows.push(clue(lines[1 + r]));
  for (let c = 0; c < width; c++) cols.push(clue(lines[1 + height + c]));
  return { width, height, rows, cols };
}

function main() {
  const ids = readdirSync(INPUT_DIR).sort();
  for (const id of ids) {
    const { width, height, rows, cols } = parsePuzzle(
      readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'),
    );
    const grid = solvePuzzle(width, height, rows, cols);
    const out = [];
    for (let r = 0; r < height; r++) {
      let s = '';
      for (let c = 0; c < width; c++) s += grid[r * width + c] === 1 ? '#' : '.';
      out.push(s);
    }
    mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), out.join('\n') + '\n');
  }
}

main();
