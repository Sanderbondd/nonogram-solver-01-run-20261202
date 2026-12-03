// Nonogram solver — make.fun "Build the best nonogram solver, 2 December 2026".
//
// One program answers a whole set in a single run: it reads /input/<id>/puzzle.txt
// for every instance id and writes /output/<id>/solution.txt. Plain JavaScript in a
// .ts file (Node 22 runs it as-is); only node:fs / node:path are used, no network,
// no clock, no randomness — two runs on the same input write identical bytes.
//
// Method
// ------
// 1. Exact line solving. For each row/column, a forward/backward dynamic program
//    over the clue's blocks finds every placement consistent with the cells known
//    so far, and fixes the cells every placement agrees on. Lines are re-solved
//    only when a perpendicular cell changes (work queue), to a fixed point.
//    All dynamic-program tables live in scratch buffers reused across calls.
// 2. Search. When line solving stalls, branch on the line with the fewest
//    placements (counted exactly by a capped DP over every line with unknown
//    cells); each placement fixes a whole line at once, propagation runs again
//    over just the lines it touches, and depth-first search continues. If a
//    line has too many placements to enumerate, branch on one unknown cell
//    instead (filled first, then empty). Branch order is fixed, so the search
//    is fully deterministic.
// 3. Work budget, never the clock. Search nodes are counted; a per-instance cap
//    (scaled with the puzzle's area) stops the search deterministically. If the
//    cap is hit, the best-effort grid so far is written in the required format
//    (unknown cells empty) — a wrong grid scores 0, but it is still a valid
//    answer, and the cap keeps the whole set inside the 60 s wall.
//
// A puzzle is guaranteed to have at least one solution, and any grid satisfying
// every clue scores full marks, so the search stops at the first solution found.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Line analysis (methods on Solver; they use its reusable scratch buffers).
//
// cells: Int8Array of length L, UNKNOWN / FILLED / EMPTY.
// clue:  array of block lengths (empty array = the line must be all empty).
//
// lineForced returns an Int8Array view of forced values (0 = not forced) or
// null on contradiction. countPlacements returns the number of consistent
// placements, capped at `cap` (cap + 1 means "> cap"). enumeratePlacements
// lists every consistent placement as an Int8Array of FILLED / EMPTY values,
// capped at `cap` entries.
// ---------------------------------------------------------------------------

// Every consistent placement as an Int8Array of FILLED / EMPTY values.
// The caller checks the count first, so enumeration stays small.
function enumeratePlacements(cells, clue, cap) {
  const L = cells.length;
  const k = clue.length;
  const f = new Int32Array(L + 1);
  const e = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    f[i + 1] = f[i] + (cells[i] === FILLED ? 1 : 0);
    e[i + 1] = e[i] + (cells[i] === EMPTY ? 1 : 0);
  }
  const noF = (a, b) => f[b] - f[a] === 0;
  const noE = (a, b) => e[b] - e[a] === 0;
  // Minimum cells the blocks from j onward still need (blocks + separators).
  const minNeed = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) minNeed[j] = minNeed[j + 1] + clue[j] + (j + 1 < k ? 1 : 0);

  const out = [];
  const cur = new Int8Array(L).fill(EMPTY);
  // rec(j, pos): place blocks j..k-1 with block j starting at or after pos.
  // pos is the first cell after the previous block, so for j > 0 the cell at
  // pos is the mandatory separator and block j starts at pos + 1 or later;
  // every cell in [pos, s) is an empty gap cell and must not be FILLED.
  const rec = (j, pos) => {
    if (out.length >= cap) return;
    if (j === k) {
      if (noF(pos, L)) out.push(cur.slice());
      return;
    }
    const len = clue[j];
    const first = j === 0 ? pos : pos + 1;
    for (let s = first; s + len <= L && s + minNeed[j] <= L; s++) {
      if (!noF(pos, s)) break; // a filled cell in [pos, s) can never be covered
      if (!noE(s, s + len)) continue;
      for (let t = s; t < s + len; t++) cur[t] = FILLED;
      // Cells between the previous block's end and s stay EMPTY (cur's fill).
      rec(j + 1, s + len);
      for (let t = s; t < s + len; t++) cur[t] = EMPTY;
      if (out.length >= cap) return;
    }
  };
  rec(0, 0);
  return out;
}

// ---------------------------------------------------------------------------
// Puzzle solver
// ---------------------------------------------------------------------------

class Solver {
  constructor(width, height, rowClues, colClues) {
    this.w = width;
    this.h = height;
    this.rowClues = rowClues;
    this.colClues = colClues;
    this.grid = new Int8Array(width * height); // 0 unknown, 1 filled, 2 empty
    this.nodes = 0; // search nodes used (the deterministic work budget)
    this.nodeCap = 0;
    this.work = 0; // DP work units used (the time proxy: (k+1)*(L+1) a call)
    this.workCap = Infinity; // set by the driver per instance
    this.aborted = false;
    this.lineBuf = new Int8Array(Math.max(width, height));
    this.countBuf = new Int8Array(Math.max(width, height));
    // Reused propagation state (avoids reallocating per node).
    this.dirtyR = new Uint8Array(height);
    this.dirtyC = new Uint8Array(width);
    this.qR = [];
    this.qC = [];
    this.changed = [];
    // Reusable line-solver scratch, sized for the longest line / longest clue.
    this.maxL = Math.max(width, height);
    this.maxK = 0;
    for (const c of rowClues) this.maxK = Math.max(this.maxK, c.length);
    for (const c of colClues) this.maxK = Math.max(this.maxK, c.length);
    this.SW = this.maxL + 1; // stride of the DP tables
    this.sf = new Int32Array(this.SW);
    this.se = new Int32Array(this.SW);
    this.pref = new Uint8Array((this.maxK + 1) * this.SW);
    this.suff = new Uint8Array((this.maxK + 1) * this.SW);
    this.cnt = new Float64Array((this.maxK + 1) * this.SW);
    this.diff = new Int32Array(this.SW);
    this.forced = new Int8Array(this.maxL);
    this.cfBuf = new Int8Array(this.maxL); // per-cell "can be filled" (scratch)
    this.ceBuf = new Int8Array(this.maxL); // per-cell "can be empty" (scratch)
    // Cached per-cell domains from each line's last solve: rowCF/rowCE are
    // per (row, col), colCF/colCE per (col, row). A cache entry reflects the
    // line's state at its last solve, i.e. a state with no more known cells
    // than the current one, so "impossible" there stays impossible now and
    // the cache is sound for pruning placements (it may pass a placement
    // that later propagation rejects, never the reverse).
    this.rowCF = new Int8Array(height * width).fill(1);
    this.rowCE = new Int8Array(height * width).fill(1);
    this.colCF = new Int8Array(width * height).fill(1);
    this.colCE = new Int8Array(width * height).fill(1);
  }

  get(x, y) { return this.grid[y * this.w + x]; }

  // Prefix counts of FILLED / EMPTY cells into the scratch buffers.
  prefixCounts(cells) {
    const L = cells.length;
    const f = this.sf;
    const e = this.se;
    f[0] = 0;
    e[0] = 0;
    for (let i = 0; i < L; i++) {
      f[i + 1] = f[i] + (cells[i] === FILLED ? 1 : 0);
      e[i + 1] = e[i] + (cells[i] === EMPTY ? 1 : 0);
    }
  }

  // pref[j][i]: the first j blocks fit inside cells [0, i).
  // suff[j][i]: blocks j..k-1 fit inside cells [i, L).
  // (Prefix-sum comparisons are inlined: the noF/noE closures they replaced
  // cost a function call per inner-loop iteration.)
  forwardBackward(cells, clue) {
    const L = cells.length;
    const k = clue.length;
    const W = this.SW;
    const f = this.sf;
    const e = this.se;
    const pref = this.pref;
    const suff = this.suff;
    // Boundaries the loops below never write (scratch is reused across
    // calls, so stale values would poison the tables): no block fits in an
    // empty prefix, and no block fits in an empty suffix.
    for (let j = 1; j <= k; j++) pref[j * W] = 0;
    for (let j = 0; j < k; j++) suff[j * W + L] = 0;
    for (let i = 0; i <= L; i++) pref[i] = f[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const row = j * W;
      const prev = (j - 1) * W;
      for (let i = 1; i <= L; i++) {
        let ok = 0;
        if (pref[row + i - 1] && cells[i - 1] !== FILLED) ok = 1; // cell i-1 left empty
        if (!ok) {
          const s = i - len; // block j-1 occupies [s, i)
          if (s >= 0 && e[i] - e[s] === 0) {
            if (j === 1) { if (f[s] === 0) ok = 1; }
            else if (s >= 1 && cells[s - 1] !== FILLED && pref[prev + s - 1]) ok = 1;
          }
        }
        pref[row + i] = ok;
      }
    }
    for (let i = 0; i <= L; i++) suff[k * W + i] = f[L] - f[i] === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const row = j * W;
      const next = (j + 1) * W;
      for (let i = L - 1; i >= 0; i--) {
        let ok = 0;
        if (cells[i] !== FILLED && suff[row + i + 1]) ok = 1; // cell i left empty
        if (!ok) {
          const end = i + len; // block j occupies [i, end)
          if (end <= L && e[end] - e[i] === 0) {
            if (j === k - 1) { if (f[L] - f[end] === 0) ok = 1; }
            else if (end < L && cells[end] !== FILLED && suff[next + end + 1]) ok = 1;
          }
        }
        suff[row + i] = ok;
      }
    }
  }

  // Cells forced by the line: every consistent placement agrees on them.
  // Returns a view of the scratch `forced` buffer, or null on contradiction.
  lineForced(cells, clue) {
    const L = cells.length;
    const k = clue.length;
    const W = this.SW;
    this.work += (k + 1) * (L + 1);
    this.prefixCounts(cells);
    const f = this.sf;
    const e = this.se;
    this.forwardBackward(cells, clue);
    const pref = this.pref;
    const suff = this.suff;
    if (!pref[k * W + L]) return null; // no placement fits: contradiction

    // A cell can be filled iff some block of some placement covers it. Mark
    // every valid block position (j, s) once with a difference array over
    // [s, s+len). A cell can be empty iff some split of the blocks leaves it
    // out: pref[j][i] && suff[j][i+1] for some j. (No shortcut over j: pref
    // is not monotone in j, since the j-th block may be the one covering a
    // filled cell near i.)
    const diff = this.diff;
    diff.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      const prow = j * W;
      const srow = (j + 1) * W;
      for (let s = 0; s + len <= L; s++) {
        if (e[s + len] - e[s] !== 0) continue;
        let preOk;
        if (j === 0) preOk = f[s] === 0;
        else preOk = s >= 1 && cells[s - 1] !== FILLED && pref[prow + s - 1];
        if (!preOk) continue;
        const end = s + len;
        let sufOk;
        if (j === k - 1) sufOk = f[L] - f[end] === 0;
        else sufOk = end < L && cells[end] !== FILLED && suff[srow + end + 1];
        if (!sufOk) continue;
        diff[s]++;
        diff[end]--;
      }
    }
    const forced = this.forced;
    const cfBuf = this.cfBuf;
    const ceBuf = this.ceBuf;
    let run = 0;
    for (let i = 0; i < L; i++) {
      run += diff[i];
      const canFill = run > 0;
      let canEmpty = false;
      if (cells[i] !== FILLED) {
        for (let j = 0; j <= k; j++) {
          if (pref[j * W + i] && suff[j * W + i + 1]) { canEmpty = true; break; }
        }
      }
      if (!canFill && !canEmpty) return null; // contradiction (defensive)
      cfBuf[i] = canFill ? 1 : 0;
      ceBuf[i] = canEmpty ? 1 : 0;
      forced[i] = canFill && !canEmpty ? FILLED : canEmpty && !canFill ? EMPTY : 0;
    }
    return forced;
  }

  // Exact number of consistent placements, capped at `cap` (cap + 1 means
  // "> cap"). Reuses the scratch count table.
  countPlacements(cells, clue, cap) {
    const L = cells.length;
    const k = clue.length;
    const W = this.SW;
    this.work += ((k + 1) * (L + 1)) >> 2; // one DP pass, ~a quarter of lineForced
    this.prefixCounts(cells);
    const f = this.sf;
    const e = this.se;
    const cnt = this.cnt;
    // Boundary the loops below never write: no block fits in an empty prefix.
    for (let j = 1; j <= k; j++) cnt[j * W] = 0;
    for (let i = 0; i <= L; i++) cnt[i] = f[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const row = j * W;
      const prev = (j - 1) * W;
      for (let i = 1; i <= L; i++) {
        let v = 0;
        if (cells[i - 1] !== FILLED) v += cnt[row + i - 1];
        const s = i - len;
        if (s >= 0 && e[i] - e[s] === 0) {
          if (j === 1) { if (f[s] === 0) v += 1; }
          else if (s >= 1 && cells[s - 1] !== FILLED) v += cnt[prev + s - 1];
        }
        cnt[row + i] = v > cap ? cap + 1 : v;
      }
    }
    return cnt[k * W + L];
  }

  // Copy one line's cells into lineBuf, run the exact line solver, write the
  // forced cells back. Returns false on contradiction, else the number of
  // newly fixed cells (and fills `changed` with the (x, y) of each fix).
  solveLine(isRow, idx, changed) {
    const isR = isRow;
    const L = isR ? this.w : this.h;
    const clue = isR ? this.rowClues[idx] : this.colClues[idx];
    // A view of exactly L cells: the shared buffer is max(w, h) long, and
    // the stale tail beyond L must never reach the line solver.
    const buf = this.lineBuf.subarray(0, L);
    if (isR) {
      for (let x = 0; x < L; x++) buf[x] = this.grid[idx * this.w + x];
    } else {
      for (let y = 0; y < L; y++) buf[y] = this.grid[y * this.w + idx];
    }
    const forced = this.lineForced(buf, clue);
    if (forced === null) return -1;
    // Refresh this line's cached domains (see the constructor's note).
    if (isR) {
      for (let i = 0; i < L; i++) {
        this.rowCF[idx * this.w + i] = this.cfBuf[i];
        this.rowCE[idx * this.w + i] = this.ceBuf[i];
      }
    } else {
      for (let i = 0; i < L; i++) {
        this.colCF[idx * this.h + i] = this.cfBuf[i];
        this.colCE[idx * this.h + i] = this.ceBuf[i];
      }
    }
    let fixed = 0;
    for (let i = 0; i < L; i++) {
      if (forced[i] !== 0 && buf[i] === UNKNOWN) {
        if (isR) this.grid[idx * this.w + i] = forced[i];
        else this.grid[i * this.w + idx] = forced[i];
        changed.push(isR ? i : idx, isR ? idx : i); // (x, y) of the fixed cell
        fixed++;
      }
    }
    return fixed;
  }

  // Line solving to a fixed point, driven by a work queue.
  // initR / initC are the rows / columns to start from (null = all lines);
  // only lines that touch a newly fixed cell are ever re-queued, so a call
  // after one branch re-solves a small neighbourhood, not the whole grid.
  // Returns false on contradiction.
  propagate(initR, initC) {
    const qR = this.qR;
    const qC = this.qC;
    const dirtyR = this.dirtyR;
    const dirtyC = this.dirtyC;
    qR.length = 0;
    qC.length = 0;
    dirtyR.fill(0);
    dirtyC.fill(0);
    if (initR === null) {
      for (let y = 0; y < this.h; y++) { dirtyR[y] = 1; qR.push(y); }
    } else {
      for (const y of initR) if (!dirtyR[y]) { dirtyR[y] = 1; qR.push(y); }
    }
    if (initC === null) {
      for (let x = 0; x < this.w; x++) { dirtyC[x] = 1; qC.push(x); }
    } else {
      for (const x of initC) if (!dirtyC[x]) { dirtyC[x] = 1; qC.push(x); }
    }
    const changed = this.changed;
    while (qR.length > 0 || qC.length > 0) {
      while (qR.length > 0) {
        const y = qR.pop();
        dirtyR[y] = 0;
        changed.length = 0;
        const r = this.solveLine(true, y, changed);
        if (r < 0) return false;
        for (let t = 0; t < changed.length; t += 2) {
          const x = changed[t];
          if (!dirtyC[x]) { dirtyC[x] = 1; qC.push(x); }
        }
      }
      while (qC.length > 0) {
        const x = qC.pop();
        dirtyC[x] = 0;
        changed.length = 0;
        const r = this.solveLine(false, x, changed);
        if (r < 0) return false;
        for (let t = 0; t < changed.length; t += 2) {
          const y = changed[t + 1];
          if (!dirtyR[y]) { dirtyR[y] = 1; qR.push(y); }
        }
      }
    }
    return true;
  }

  isSolved() {
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === UNKNOWN) return false;
    return true;
  }

  // The unknown cell count of one line (0 = fully fixed).
  lineUnknowns(isRow, idx) {
    let n = 0;
    if (isRow) {
      for (let x = 0; x < this.w; x++) if (this.grid[idx * this.w + x] === UNKNOWN) n++;
    } else {
      for (let y = 0; y < this.h; y++) if (this.grid[y * this.w + idx] === UNKNOWN) n++;
    }
    return n;
  }

  // Read one line's cells into a fresh array (for placement counting).
  lineCells(isRow, idx) {
    if (isRow) return this.grid.slice(idx * this.w, (idx + 1) * this.w);
    const out = new Int8Array(this.h);
    for (let y = 0; y < this.h; y++) out[y] = this.grid[y * this.w + idx];
    return out;
  }

  // The same, into the reusable count buffer (returned as a view of length
  // L); only for short-lived reads such as placement counting.
  lineCellsInto(isRow, idx) {
    const L = isRow ? this.w : this.h;
    const buf = this.countBuf.subarray(0, L);
    if (isRow) {
      for (let x = 0; x < L; x++) buf[x] = this.grid[idx * this.w + x];
    } else {
      for (let y = 0; y < L; y++) buf[y] = this.grid[y * this.w + idx];
    }
    return buf;
  }

  // Pick the branch line: the line with the fewest placements (> 1), counted
  // exactly over every line with unknown cells. Ties go to fewer unknowns,
  // then rows before columns, then the lowest index.
  // Returns {isRow, idx, count, unknowns} or null when nothing is branchable.
  chooseBranch() {
    const PLACEMENT_CAP = 128;
    let best = null;
    const consider = (isRow, idx, u) => {
      const clue = isRow ? this.rowClues[idx] : this.colClues[idx];
      const n = this.countPlacements(this.lineCellsInto(isRow, idx), clue, PLACEMENT_CAP);
      if (n <= 1) return false; // propagation would have fixed it; defensive
      // Replace on fewer placements, or on a tie fewer unknowns. Rows are
      // scanned first and in order, so full ties keep the earliest row.
      if (best === null || n < best.count || (n === best.count && u < best.unknowns)) {
        best = { isRow, idx, count: n, unknowns: u };
      }
      return n === 2;
    };
    for (let y = 0; y < this.h; y++) {
      const u = this.lineUnknowns(true, y);
      if (u === 0) continue;
      if (consider(true, y, u)) return best; // cannot do better than binary
    }
    for (let x = 0; x < this.w; x++) {
      const u = this.lineUnknowns(false, x);
      if (u === 0) continue;
      if (consider(false, x, u)) return best;
    }
    return best;
  }

  // Snapshot / restore the cached per-line domains alongside the grid.
  // The cache is refreshed by propagation as the search descends, so after
  // backtracking it must be restored too: a cache entry from a deeper state
  // (more known cells) would wrongly prune placements in the weaker state.
  saveCache() {
    return [this.rowCF.slice(), this.rowCE.slice(), this.colCF.slice(), this.colCE.slice()];
  }
  restoreCache(c) {
    this.rowCF.set(c[0]);
    this.rowCE.set(c[1]);
    this.colCF.set(c[2]);
    this.colCE.set(c[3]);
  }

  // Depth-first search. The grid is already propagated on entry; each branch
  // applies one option, propagates only the lines it touches, and recurses.
  // Returns true when a full solution is found.
  search() {
    if (this.aborted) return false;
    this.nodes++;
    if (this.nodes > this.nodeCap || this.work > this.workCap) {
      this.aborted = true;
      return false;
    }
    if (this.isSolved()) return true;

    let best = this.chooseBranch();
    if (best === null) {
      // Defensive: unknowns remain but no line looks branchable (a count /
      // propagation disagreement). Fall back to branching on the first
      // unknown cell so the search can always proceed.
      if (this.isSolved()) return true;
      let bx = -1;
      let by = -1;
      outer: for (let y = 0; y < this.h; y++) {
        for (let x = 0; x < this.w; x++) {
          if (this.grid[y * this.w + x] === UNKNOWN) { bx = x; by = y; break outer; }
        }
      }
      if (bx < 0) return false;
      const saved = this.grid.slice();
      const savedCache = this.saveCache();
      for (const v of [FILLED, EMPTY]) {
        this.grid.set(saved);
        this.restoreCache(savedCache);
        this.grid[by * this.w + bx] = v;
        if (this.propagate([by], [bx]) && this.search()) return true;
        if (this.aborted) return false;
      }
      this.grid.set(saved);
      this.restoreCache(savedCache);
      return false;
    }

    const saved = this.grid.slice();
    const savedCache = this.saveCache();
    const L = best.isRow ? this.w : this.h;
    const clue = best.isRow ? this.rowClues[best.idx] : this.colClues[best.idx];
    if (best.count <= 128) {
      // Branch on the line's placements: each fixes the whole line at once.
      const cells = this.lineCells(best.isRow, best.idx);
      let placements = enumeratePlacements(cells, clue, 128);
      // Prune placements against the perpendicular lines' cached domains
      // (see the constructor): a placement that sets a cell to a value its
      // column/row already rules out cannot be part of any solution. This
      // is a cheap O(L) check per placement, and it keeps most placements
      // from ever reaching a full propagation. The true placement always
      // passes, since the cache reflects a state with no more known cells.
      const w = this.w;
      const h = this.h;
      placements = placements.filter((p) => {
        if (best.isRow) {
          const y = best.idx;
          for (let i = 0; i < L; i++) {
            if (saved[y * w + i] !== UNKNOWN) continue;
            if (p[i] === FILLED) { if (this.colCF[i * h + y] === 0) return false; }
            else if (this.colCE[i * h + y] === 0) return false;
          }
        } else {
          const x = best.idx;
          for (let i = 0; i < L; i++) {
            if (saved[i * w + x] !== UNKNOWN) continue;
            if (p[i] === FILLED) { if (this.rowCF[i * w + x] === 0) return false; }
            else if (this.rowCE[i * w + x] === 0) return false;
          }
        }
        return true;
      });
      for (const p of placements) {
        this.grid.set(saved);
        this.restoreCache(savedCache);
        // Apply the placement; only the perpendicular lines of the newly
        // fixed cells need re-solving (the branched line is now fully set).
        const dirtyR = [];
        const dirtyC = [];
        for (let i = 0; i < L; i++) {
          if (best.isRow) {
            if (saved[best.idx * this.w + i] === UNKNOWN) {
              this.grid[best.idx * this.w + i] = p[i];
              dirtyC.push(i);
            }
          } else {
            if (saved[i * this.w + best.idx] === UNKNOWN) {
              this.grid[i * this.w + best.idx] = p[i];
              dirtyR.push(i);
            }
          }
        }
        if (this.propagate(dirtyR, dirtyC) && this.search()) return true;
        if (this.aborted) return false;
      }
      this.grid.set(saved);
      this.restoreCache(savedCache);
      return false;
    }

    // Too many placements to enumerate: branch on a single unknown cell of
    // the most constrained line instead (filled first, then empty).
    let bi = -1;
    for (let i = 0; i < L; i++) {
      const v = best.isRow ? this.grid[best.idx * this.w + i] : this.grid[i * this.w + best.idx];
      if (v === UNKNOWN) { bi = i; break; }
    }
    for (const v of [FILLED, EMPTY]) {
      this.grid.set(saved);
      this.restoreCache(savedCache);
      if (best.isRow) this.grid[best.idx * this.w + bi] = v;
      else this.grid[bi * this.w + best.idx] = v;
      if (this.propagate(best.isRow ? [best.idx] : [bi], best.isRow ? [bi] : [best.idx]) &&
          this.search()) return true;
      if (this.aborted) return false;
    }
    this.grid.set(saved);
    this.restoreCache(savedCache);
    return false;
  }

  // Solve one puzzle. nodeCap scales with the area so bigger puzzles get a
  // bigger (still deterministic) search budget.
  solve() {
    this.nodeCap = 4000 + 14 * this.w * this.h;
    this.nodes = 0;
    this.aborted = false;
    if (!this.propagate(null, null)) return this.isSolved();
    this.search();
    return this.isSolved();
  }

  // The answer text: '#' filled, '.' empty (unknowns written as empty).
  text() {
    const lines = [];
    for (let y = 0; y < this.h; y++) {
      let s = '';
      for (let x = 0; x < this.w; x++) s += this.grid[y * this.w + x] === FILLED ? '#' : '.';
      lines.push(s);
    }
    return lines.join('\n') + '\n';
  }
}

// ---------------------------------------------------------------------------
// Driver: one run over the whole set.
// ---------------------------------------------------------------------------

function parsePuzzle(text) {
  const lines = text.split('\n').map((l) => l.trim()).filter((l) => l.length > 0);
  const [width, height] = lines[0].split(/\s+/).map(Number);
  const clue = (line) => (line === '0' ? [] : line.split(/\s+/).map(Number));
  const rowClues = lines.slice(1, 1 + height).map(clue);
  const colClues = lines.slice(1 + height, 1 + height + width).map(clue);
  if (rowClues.length !== height || colClues.length !== width) {
    throw new Error('puzzle.txt: clue count does not match size');
  }
  return { width, height, rowClues, colClues };
}

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Deterministic work budgeting (no clock reads: the budget is counted in DP
// work units, ~44M a second on this machine). The whole set is held to
// WORK_BUDGET_TOTAL so a hard instance can never push the run past the
// 60 s wall; each instance also has its own cap by size tier, so an early
// unsolvable instance cannot starve the later ones. Instances after the
// budget is spent still get their (cheap) root propagation and a formatted
// best-effort grid.
const WORK_BUDGET_TOTAL = 800 * 1000 * 1000;
const WORK_CAP_SMALL = 100 * 1000 * 1000; // <= 30 a side: solves in ms
const WORK_CAP_MEDIUM = 400 * 1000 * 1000; // 40-50 a side
const WORK_CAP_LARGE = 40 * 1000 * 1000; // 60-70 a side: a short shot only
let workRemaining = WORK_BUDGET_TOTAL;

for (const id of readdirSync(INPUT).sort()) {
  let puzzle;
  try {
    puzzle = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
  } catch {
    continue; // no readable puzzle for this id; leave it unanswered
  }
  const solver = new Solver(puzzle.width, puzzle.height, puzzle.rowClues, puzzle.colClues);
  const area = puzzle.width * puzzle.height;
  const tierCap = area <= 1000 ? WORK_CAP_SMALL : area <= 2500 ? WORK_CAP_MEDIUM : WORK_CAP_LARGE;
  solver.workCap = Math.max(0, Math.min(tierCap, workRemaining));
  const solved = solver.solve();
  workRemaining = Math.max(0, workRemaining - solver.work);
  if (process.env.NONO_DEBUG) {
    console.error(`${id}: ${puzzle.width}x${puzzle.height} solved=${solved} nodes=${solver.nodes} work=${solver.work} aborted=${solver.aborted}`);
  }
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), solver.text());
}
