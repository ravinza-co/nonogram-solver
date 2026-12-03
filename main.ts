// Nonogram solver — local entry for a graded bounty-style task.
// Plain JS-compatible TypeScript (erasable types only; runs under Node 22+ type stripping).
//
// Method: exact per-line placement DP (forward/backward automaton) derives forced
// cells; rows/columns propagate to a fixpoint; DFS branches on the most constrained
// line (enumerating its placements when few, else its most ambiguous cell), with
// trail-based undo and Zobrist-hash pruning of failed states. On budget exhaustion
// it outputs a best-effort grid (placement-probability fill + violation hill-climb).

import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

export const CONFIG = {
  FILLED: '#',
  EMPTY: '.',
  TOTAL_BUDGET_MS: 52000,
  OUTPUT_FILES: ['solution.txt', 'grid.txt', 'answer.txt'],
  PLACEMENT_BRANCH_MAX: 48,
  PLACEMENT_ENUM_CAP: 4096,
};

// ---------------------------------------------------------------- RNG / utils

export function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function hashSeed(str) {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

function clamp(v, lo, hi) { return v < lo ? lo : v > hi ? hi : v; }

export function budgetForArea(area) {
  // Deterministic node budget (primary limit). Calibrated in local tests so the
  // whole 10-puzzle set finishes well inside the 60 s wall clock.
  return clamp(Math.round(area * 30), 4000, 220000);
}

// ------------------------------------------------------- line placement DP
// Automaton states before a cell:
//   B(j): between blocks, next block is j          (j = 0..k)
//   F(j): block j-1 just finished, next block is j (j = 1..k); next cell must be empty
//   I(j,r): inside block j, r more filled cells required (r >= 1)
// Accept at end of line: B(k) or F(k).

const automatonCache = new Map();
const automatonWeak = new WeakMap();

function buildAutomaton(clue) {
  let auto = automatonWeak.get(clue);
  if (auto) return auto;
  const key = clue.join(',');
  auto = automatonCache.get(key);
  if (auto) { automatonWeak.set(clue, auto); return auto; }
  const k = clue.length;
  const idB = (j) => j;
  const idF = (j) => k + 1 + (j - 1);
  let nextId = k + 1 + k;
  const idI = new Map();
  for (let j = 0; j < k; j++) {
    for (let r = 1; r <= clue[j] - 1; r++) idI.set(j + ':' + r, nextId++);
  }
  const S = nextId;
  const transF = new Int16Array(S).fill(-1);
  const transE = new Int16Array(S).fill(-1);
  const accept = new Uint8Array(S);
  for (let j = 0; j <= k; j++) {
    transE[idB(j)] = idB(j);
    if (j < k) transF[idB(j)] = clue[j] === 1 ? idF(j + 1) : idI.get(j + ':' + (clue[j] - 1));
  }
  for (let j = 1; j <= k; j++) transE[idF(j)] = idB(j);
  for (let j = 0; j < k; j++) {
    for (let r = 1; r <= clue[j] - 1; r++) {
      transF[idI.get(j + ':' + r)] = r - 1 === 0 ? idF(j + 1) : idI.get(j + ':' + (r - 1));
    }
  }
  accept[idB(k)] = 1;
  if (k >= 1) accept[idF(k)] = 1;
  auto = { transF, transE, accept, S, start: idB(0), key };
  automatonCache.set(key, auto);
  automatonWeak.set(clue, auto);
  return auto;
}

const lineCache = new Map();
const LINE_CACHE_CAP = 160000;
let analyzeScratch = null;

// vals: Int8Array (0 unknown, 1 filled, -1 empty), length n. clue: number[].
function analyzeLine(vals, n, clue) {
  const parts = new Array(n);
  for (let i = 0; i < n; i++) parts[i] = vals[i] === 1 ? '1' : vals[i] === -1 ? '2' : '0';
  const key = buildAutomaton(clue).key + '|' + parts.join('');
  const cached = lineCache.get(key);
  if (cached) return cached;

  const { transF, transE, accept, S, start } = buildAutomaton(clue);
  const need = (n + 1) * S;
  if (!analyzeScratch || analyzeScratch.cap < need) {
    analyzeScratch = {
      cap: need,
      fwd: new Uint8Array(need),
      bwd: new Uint8Array(need),
      fcnt: new Float64Array(need),
      bcnt: new Float64Array(need),
    };
  }
  const fwdA = analyzeScratch.fwd, bwdA = analyzeScratch.bwd;
  const fcntA = analyzeScratch.fcnt, bcntA = analyzeScratch.bcnt;
  fwdA.fill(0, 0, need); bwdA.fill(0, 0, need); fcntA.fill(0, 0, need); bcntA.fill(0, 0, need);
  const fwd = (i) => fwdA.subarray(i * S, (i + 1) * S);
  const bwd = (i) => bwdA.subarray(i * S, (i + 1) * S);
  const fcnt = (i) => fcntA.subarray(i * S, (i + 1) * S);
  const bcnt = (i) => bcntA.subarray(i * S, (i + 1) * S);
  fwd(0)[start] = 1;
  fcnt(0)[start] = 1;
  let logScale = 0;
  for (let i = 0; i < n; i++) {
    const v = vals[i];
    const f = fwd(i), fn = fwd(i + 1), c = fcnt(i), cn = fcnt(i + 1);
    for (let s = 0; s < S; s++) {
      if (!f[s]) continue;
      if (v !== -1 && transF[s] >= 0) { fn[transF[s]] = 1; cn[transF[s]] += c[s]; }
      if (v !== 1 && transE[s] >= 0) { fn[transE[s]] = 1; cn[transE[s]] += c[s]; }
    }
    let mx = 0;
    for (let s = 0; s < S; s++) if (cn[s] > mx) mx = cn[s];
    if (mx > 0) {
      for (let s = 0; s < S; s++) cn[s] /= mx;
      logScale += Math.log(mx);
    }
  }
  for (let s = 0; s < S; s++) { bwd(n)[s] = accept[s]; bcnt(n)[s] = accept[s]; }
  for (let i = n - 1; i >= 0; i--) {
    const v = vals[i];
    const b = bwd(i), bn = bwd(i + 1), c = bcnt(i), cn = bcnt(i + 1);
    for (let s = 0; s < S; s++) {
      let ok = 0, ways = 0;
      if (v !== -1 && transF[s] >= 0 && bn[transF[s]]) { ok = 1; ways += cn[transF[s]]; }
      if (v !== 1 && transE[s] >= 0 && bn[transE[s]]) { ok = 1; ways += cn[transE[s]]; }
      b[s] = ok; c[s] = ways;
    }
    let mx = 0;
    for (let s = 0; s < S; s++) if (c[s] > mx) mx = c[s];
    if (mx > 0) for (let s = 0; s < S; s++) c[s] /= mx;
  }

  const contradiction = !bwd(0)[start];
  const prob = new Float64Array(n);
  const forced = [];
  let ambiguous = 0;
  let placementsLog = -Infinity;
  if (!contradiction) {
    let acceptWays = 0;
    for (let s = 0; s < S; s++) if (accept[s]) acceptWays += fcnt(n)[s];
    placementsLog = logScale + Math.log(Math.max(acceptWays, 1e-300));
    for (let i = 0; i < n; i++) {
      const v = vals[i];
      if (v === 1) { prob[i] = 1; continue; }
      if (v === -1) { prob[i] = 0; continue; }
      let canF = 0, canE = 0, waysF = 0, waysE = 0;
      const f = fwd(i), bn = bwd(i + 1), c = fcnt(i), cn = bcnt(i + 1);
      for (let s = 0; s < S; s++) {
        if (!f[s]) continue;
        if (transF[s] >= 0 && bn[transF[s]]) { canF = 1; waysF += c[s] * cn[transF[s]]; }
        if (transE[s] >= 0 && bn[transE[s]]) { canE = 1; waysE += c[s] * cn[transE[s]]; }
      }
      const tot = waysF + waysE;
      prob[i] = tot > 0 ? waysF / tot : 0.5;
      if (canF && !canE) forced.push([i, 1]);
      else if (canE && !canF) forced.push([i, -1]);
      else ambiguous++;
    }
  }
  const result = { contradiction, forced, prob, placementsLog, ambiguous };
  if (lineCache.size >= LINE_CACHE_CAP) lineCache.clear();
  lineCache.set(key, result);
  return result;
}

// Sample placements of one line weighted by cell beliefs (DP-guided sampling),
// deduplicated and ranked by belief log-likelihood. Used to branch on whole
// lines when exact placement enumeration is infeasible.
function samplePlacements(vals, n, clue, beliefsLine, rng, K) {
  const { transF, transE, accept, S, start } = buildAutomaton(clue);
  const wf = new Float64Array(n);
  const we = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    if (vals[i] === 1) { wf[i] = 1; we[i] = 0; }
    else if (vals[i] === -1) { wf[i] = 0; we[i] = 1; }
    else { const pr = sigmoid(clamp(beliefsLine[i], -25, 25)); wf[i] = pr; we[i] = 1 - pr; }
  }
  const bwd = [];
  for (let i = 0; i <= n; i++) bwd.push(new Float64Array(S));
  for (let s = 0; s < S; s++) bwd[n][s] = accept[s];
  for (let i = n - 1; i >= 0; i--) {
    for (let s = 0; s < S; s++) {
      let ways = 0;
      if (transF[s] >= 0) ways += wf[i] * bwd[i + 1][transF[s]];
      if (transE[s] >= 0) ways += we[i] * bwd[i + 1][transE[s]];
      bwd[i][s] = ways;
    }
    let mx = 0;
    for (let s = 0; s < S; s++) if (bwd[i][s] > mx) mx = bwd[i][s];
    if (mx > 0) for (let s = 0; s < S; s++) bwd[i][s] /= mx;
  }
  if (bwd[0][start] <= 0) return [];
  const seen = new Set();
  const out = [];
  for (let k = 0; k < K; k++) {
    const cur = new Int8Array(n);
    let state = start;
    let ok = true;
    for (let i = 0; i < n; i++) {
      const wF = transF[state] >= 0 ? wf[i] * bwd[i + 1][transF[state]] : 0;
      const wE = transE[state] >= 0 ? we[i] * bwd[i + 1][transE[state]] : 0;
      const tot = wF + wE;
      if (tot <= 0) { ok = false; break; }
      if (rng() * tot < wF) { cur[i] = 1; state = transF[state]; }
      else { cur[i] = -1; state = transE[state]; }
    }
    if (!ok || !accept[state]) continue;
    const key = cur.join(',');
    if (seen.has(key)) continue;
    seen.add(key);
    let score = 0;
    for (let i = 0; i < n; i++) {
      if (vals[i] !== 0) continue;
      const pr = clamp(wf[i], 0.01, 0.99);
      score += cur[i] === 1 ? Math.log(pr) : Math.log(1 - pr);
    }
    out.push({ p: cur, score });
  }
  out.sort((a, b) => b.score - a.score);
  return out.slice(0, 12).map((o) => o.p);
}

// Enumerate full placements of one line consistent with vals. Returns null if
// the count exceeds cap. Placements are Int8Array(n) of 1/-1.
function enumeratePlacements(vals, n, clue, cap) {
  const { transF, transE, accept, S, start } = buildAutomaton(clue);
  const bwd = [];
  for (let i = 0; i <= n; i++) bwd.push(new Uint8Array(S));
  for (let s = 0; s < S; s++) bwd[n][s] = accept[s];
  for (let i = n - 1; i >= 0; i--) {
    const v = vals[i];
    for (let s = 0; s < S; s++) {
      bwd[i][s] =
        (v !== -1 && transF[s] >= 0 && bwd[i + 1][transF[s]]) ||
        (v !== 1 && transE[s] >= 0 && bwd[i + 1][transE[s]]) ? 1 : 0;
    }
  }
  if (!bwd[0][start]) return [];
  const out = [];
  const cur = new Int8Array(n);
  let overflow = false;
  (function gen(i, s) {
    if (overflow) return;
    if (i === n) {
      if (accept[s]) {
        out.push(Int8Array.from(cur));
        if (out.length > cap) overflow = true;
      }
      return;
    }
    const v = vals[i];
    if (v !== -1 && transF[s] >= 0 && bwd[i + 1][transF[s]]) { cur[i] = 1; gen(i + 1, transF[s]); }
    if (overflow) return;
    if (v !== 1 && transE[s] >= 0 && bwd[i + 1][transE[s]]) { cur[i] = -1; gen(i + 1, transE[s]); }
  })(0, start);
  return overflow ? null : out;
}

// ------------------------------------------- belief propagation (weighted DP)
// Weighted line DP: cavity log-odds per cell act as weights; the returned
// message log-odds for a cell exclude that cell's own weight (factor-to-
// variable message). Iterating row/column messages (loopy BP) sharpens cell
// beliefs on planted random puzzles where exact line propagation alone is weak.

function sigmoid(x) { return 1 / (1 + Math.exp(-x)); }

function weightedMarginals(vals, n, clue, cavity, scratch) {
  const { transF, transE, accept, S, start } = buildAutomaton(clue);
  const wf = scratch ? scratch.wf : new Float64Array(n);
  const we = scratch ? scratch.we : new Float64Array(n);
  for (let i = 0; i < n; i++) {
    if (vals[i] === 1) { wf[i] = 1; we[i] = 0; }
    else if (vals[i] === -1) { wf[i] = 0; we[i] = 1; }
    else { const p = sigmoid(clamp(cavity[i], -25, 25)); wf[i] = p; we[i] = 1 - p; }
  }
  const need = (n + 1) * S;
  const fwdA = scratch ? scratch.fwd : new Float64Array(need);
  const bwdA = scratch ? scratch.bwd : new Float64Array(need);
  fwdA.fill(0, 0, need); bwdA.fill(0, 0, need);
  const fwd = (i) => fwdA.subarray(i * S, (i + 1) * S);
  const bwd = (i) => bwdA.subarray(i * S, (i + 1) * S);
  fwd(0)[start] = 1;
  for (let i = 0; i < n; i++) {
    const f = fwd(i), fn = fwd(i + 1);
    for (let s = 0; s < S; s++) {
      if (!f[s]) continue;
      if (transF[s] >= 0 && wf[i] > 0) fn[transF[s]] += f[s] * wf[i];
      if (transE[s] >= 0 && we[i] > 0) fn[transE[s]] += f[s] * we[i];
    }
    let mx = 0;
    for (let s = 0; s < S; s++) if (fn[s] > mx) mx = fn[s];
    if (mx > 0) for (let s = 0; s < S; s++) fn[s] /= mx;
  }
  for (let s = 0; s < S; s++) bwd(n)[s] = accept[s];
  for (let i = n - 1; i >= 0; i--) {
    const b = bwd(i), bn = bwd(i + 1);
    for (let s = 0; s < S; s++) {
      let ways = 0;
      if (transF[s] >= 0) ways += wf[i] * bn[transF[s]];
      if (transE[s] >= 0) ways += we[i] * bn[transE[s]];
      b[s] = ways;
    }
    let mx = 0;
    for (let s = 0; s < S; s++) if (b[s] > mx) mx = b[s];
    if (mx > 0) for (let s = 0; s < S; s++) b[s] /= mx;
  }
  if (bwd(0)[start] <= 0) return null;
  const msg = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    if (vals[i] === 1) { msg[i] = 25; continue; }
    if (vals[i] === -1) { msg[i] = -25; continue; }
    let waysF = 0, waysE = 0;
    const f = fwd(i), bn = bwd(i + 1);
    for (let s = 0; s < S; s++) {
      if (!f[s]) continue;
      if (transF[s] >= 0) waysF += f[s] * bn[transF[s]];
      if (transE[s] >= 0) waysE += f[s] * bn[transE[s]];
    }
    if (waysF <= 0 && waysE <= 0) return null;
    if (waysE <= 0) msg[i] = 25;
    else if (waysF <= 0) msg[i] = -25;
    else msg[i] = clamp(Math.log(waysF / waysE), -25, 25);
  }
  return msg;
}

export function computeBeliefs(w, h, rowClues, colClues, grid, rounds = 160, damp = 0.7, deadlineMs = Infinity) {
  const total = w * h;
  const Lrow = new Float64Array(total);
  const Lcol = new Float64Array(total);
  const buf = new Int8Array(Math.max(w, h));
  const cavity = new Float64Array(Math.max(w, h));
  let sMax = 0;
  for (const c of rowClues) sMax = Math.max(sMax, buildAutomaton(c).S);
  for (const c of colClues) sMax = Math.max(sMax, buildAutomaton(c).S);
  const scratch = {
    fwd: new Float64Array((Math.max(w, h) + 1) * sMax),
    bwd: new Float64Array((Math.max(w, h) + 1) * sMax),
    wf: new Float64Array(Math.max(w, h)),
    we: new Float64Array(Math.max(w, h)),
  };
  let maxDelta = Infinity;
  let used = 0;
  const prevSign = new Int8Array(total);
  for (let round = 0; round < rounds; round++) {
    if (Date.now() > deadlineMs) break;
    used = round + 1;
    maxDelta = 0;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) { buf[x] = grid[y * w + x]; cavity[x] = Lcol[y * w + x]; }
      const msg = weightedMarginals(buf, w, rowClues[y], cavity, scratch);
      if (!msg) return null;
      for (let x = 0; x < w; x++) {
        const idx = y * w + x;
        const nv = (1 - damp) * Lrow[idx] + damp * msg[x];
        maxDelta = Math.max(maxDelta, Math.abs(nv - Lrow[idx]));
        Lrow[idx] = nv;
      }
    }
    for (let x = 0; x < w; x++) {
      for (let y = 0; y < h; y++) { buf[y] = grid[y * w + x]; cavity[y] = Lrow[y * w + x]; }
      const msg = weightedMarginals(buf, h, colClues[x], cavity, scratch);
      if (!msg) return null;
      for (let y = 0; y < h; y++) {
        const idx = y * w + x;
        const nv = (1 - damp) * Lcol[idx] + damp * msg[y];
        maxDelta = Math.max(maxDelta, Math.abs(nv - Lcol[idx]));
        Lcol[idx] = nv;
      }
    }
    if (maxDelta < 0.02) break;
    if (round >= 20) {
      let conf = 0;
      for (let i = 0; i < total; i++) if (Math.abs(Lrow[i] + Lcol[i]) >= 6) conf++;
      if (conf / total > 0.995) break;
    }
  }
  const L = new Float64Array(total);
  for (let i = 0; i < total; i++) {
    L[i] = grid[i] === 1 ? 30 : grid[i] === -1 ? -30 : clamp(Lrow[i] + Lcol[i], -30, 30);
  }
  return { L, roundsUsed: used, maxDelta };
}

// ------------------------------------------------------------------ solver

export function computeClues(grid01, w, h) {
  const rowClues = [];
  const colClues = [];
  for (let y = 0; y < h; y++) {
    const runs = [];
    let run = 0;
    for (let x = 0; x < w; x++) {
      if (grid01[y * w + x]) run++;
      else if (run) { runs.push(run); run = 0; }
    }
    if (run) runs.push(run);
    rowClues.push(runs);
  }
  for (let x = 0; x < w; x++) {
    const runs = [];
    let run = 0;
    for (let y = 0; y < h; y++) {
      if (grid01[y * w + x]) run++;
      else if (run) { runs.push(run); run = 0; }
    }
    if (run) runs.push(run);
    colClues.push(runs);
  }
  return { rowClues, colClues };
}

function runsOf(vals01, n) {
  const runs = [];
  let run = 0;
  for (let i = 0; i < n; i++) {
    if (vals01[i]) run++;
    else if (run) { runs.push(run); run = 0; }
  }
  if (run) runs.push(run);
  return runs;
}

function clueEq(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

export function verifyGrid(grid, w, h, rowClues, colClues) {
  const buf = new Uint8Array(Math.max(w, h));
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const v = grid[y * w + x];
      if (v === 0) return false;
      buf[x] = v === 1 ? 1 : 0;
    }
    if (!clueEq(runsOf(buf, w), rowClues[y])) return false;
  }
  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) buf[y] = grid[y * w + x] === 1 ? 1 : 0;
    if (!clueEq(runsOf(buf, h), colClues[x])) return false;
  }
  return true;
}

// Line-only propagation (no search). Used by the test generator's filter and
// exported for tests.
export function lineSolveOnly(w, h, rowClues, colClues) {
  const solver = createSolver(w, h, rowClues, colClues, 1);
  const all = [];
  for (let i = 0; i < h + w; i++) all.push(i);
  const ok = solver.propagate(all);
  return {
    contradiction: !ok,
    solved: ok && solver.knownCount === w * h,
    knownCount: solver.knownCount,
    grid: Int8Array.from(solver.grid),
  };
}

function createSolver(w, h, rowClues, colClues, seed) {
  const total = w * h;
  const grid = new Int8Array(total);
  const trail = [];
  const rng = mulberry32(seed);
  // Zobrist hashes for failed-state pruning (two 32-bit halves).
  const zob1 = new Uint32Array(total * 2);
  const zob2 = new Uint32Array(total * 2);
  for (let i = 0; i < total * 2; i++) {
    zob1[i] = Math.floor(rng() * 4294967296);
    zob2[i] = Math.floor(rng() * 4294967296);
  }
  const cellPriority = new Float64Array(total);
  for (let i = 0; i < total; i++) cellPriority[i] = rng();
  const linePriority = new Float64Array(h + w);
  for (let i = 0; i < h + w; i++) linePriority[i] = rng();

  const solver = {
    grid,
    rng,
    _trail: trail,
    cellPriority,
    linePriority,
    knownCount: 0,
    hash1: 0,
    hash2: 0,
    lastAnalysis: new Array(h + w).fill(null),
    bestGrid: null,
    bestKnown: -1,
    nodes: 0,
    propagate,
    setCell,
    undoTo,
    lineVals,
    lineClue,
    lineLength,
    cellIndex,
  };

  function lineLength(line) { return line < h ? w : h; }
  function lineClue(line) { return line < h ? rowClues[line] : colClues[line - h]; }
  function cellIndex(line, pos) {
    return line < h ? line * w + pos : pos * w + (line - h);
  }
  function lineVals(line, buf) {
    if (line < h) {
      buf.set(grid.subarray(line * w, line * w + w));
      return w;
    }
    const x = line - h;
    for (let p = 0; p < h; p++) buf[p] = grid[p * w + x];
    return h;
  }
  function setCell(idx, val) {
    grid[idx] = val;
    trail.push(idx);
    solver.knownCount++;
    const zi = idx * 2 + (val === 1 ? 0 : 1);
    solver.hash1 ^= zob1[zi];
    solver.hash2 ^= zob2[zi];
  }
  // Undo to checkpoint; returns affected line ids (rows/cols of undone cells).
  function undoTo(checkpoint) {
    const affected = new Set();
    while (trail.length > checkpoint) {
      const idx = trail.pop();
      const val = grid[idx];
      const zi = idx * 2 + (val === 1 ? 0 : 1);
      solver.hash1 ^= zob1[zi];
      solver.hash2 ^= zob2[zi];
      grid[idx] = 0;
      solver.knownCount--;
      affected.add(Math.floor(idx / w));
      affected.add(h + (idx % w));
    }
    return affected;
  }

  const buf = new Int8Array(Math.max(w, h));
  function propagate(initialLines) {
    const inq = new Uint8Array(h + w);
    const queue = [];
    for (const l of initialLines) if (!inq[l]) { inq[l] = 1; queue.push(l); }
    let qi = 0;
    while (qi < queue.length) {
      const line = queue[qi++];
      inq[line] = 0;
      const n = lineVals(line, buf);
      const res = analyzeLine(buf, n, lineClue(line));
      solver.lastAnalysis[line] = res;
      if (res.contradiction) return false;
      for (const [pos, val] of res.forced) {
        const idx = cellIndex(line, pos);
        if (grid[idx] === 0) {
          setCell(idx, val);
          const perp = line < h ? h + pos : pos;
          if (!inq[perp]) { inq[perp] = 1; queue.push(perp); }
        } else if (grid[idx] !== val) {
          return false;
        }
      }
    }
    return true;
  }
  return solver;
}

// Violation metric for a complete 0/1 grid: edit distance between each line's
// run sequence and its clue (substitute = |a-b|, insert/delete = run length).
function lineViolation(runs, clue) {
  const a = runs.length, b = clue.length;
  let prev = new Float64Array(b + 1);
  let cur = new Float64Array(b + 1);
  for (let j = 0; j <= b; j++) prev[j] = j === 0 ? 0 : prev[j - 1] + clue[j - 1];
  for (let i = 1; i <= a; i++) {
    cur[0] = prev[0] + runs[i - 1];
    for (let j = 1; j <= b; j++) {
      cur[j] = Math.min(
        prev[j] + runs[i - 1],
        cur[j - 1] + clue[j - 1],
        prev[j - 1] + Math.abs(runs[i - 1] - clue[j - 1]),
      );
    }
    [prev, cur] = [cur, prev];
  }
  return prev[b];
}

function gridViolation(g01, w, h, rowClues, colClues) {
  const buf = new Uint8Array(Math.max(w, h));
  let total = 0;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) buf[x] = g01[y * w + x];
    total += lineViolation(runsOf(buf, w), rowClues[y]);
  }
  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) buf[y] = g01[y * w + x];
    total += lineViolation(runsOf(buf, h), colClues[x]);
  }
  return total;
}

function hillClimb(g01, w, h, rowClues, colClues, seed, deadlineMs) {
  const g = Uint8Array.from(g01);
  const rng = mulberry32(seed ^ 0x9e3779b9);
  const order = [];
  for (let i = 0; i < w * h; i++) order.push(i);
  for (let i = order.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [order[i], order[j]] = [order[j], order[i]];
  }
  const buf = new Uint8Array(Math.max(w, h));
  const rowViol = new Float64Array(h);
  const colViol = new Float64Array(w);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) buf[x] = g[y * w + x];
    rowViol[y] = lineViolation(runsOf(buf, w), rowClues[y]);
  }
  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) buf[y] = g[y * w + x];
    colViol[x] = lineViolation(runsOf(buf, h), colClues[x]);
  }
  let total = 0;
  for (const v of rowViol) total += v;
  for (const v of colViol) total += v;
  let best = Uint8Array.from(g);
  let bestTotal = total;
  let sideways = 0;
  const sidewaysCap = w * h;
  for (let pass = 0; pass < 80 && total > 0; pass++) {
    if (Date.now() > deadlineMs) break;
    let improved = false;
    for (const idx of order) {
      if (total === 0) break;
      const x = idx % w, y = Math.floor(idx / w);
      g[idx] ^= 1;
      for (let xx = 0; xx < w; xx++) buf[xx] = g[y * w + xx];
      const nr = lineViolation(runsOf(buf, w), rowClues[y]);
      for (let yy = 0; yy < h; yy++) buf[yy] = g[yy * w + x];
      const nc = lineViolation(runsOf(buf, h), colClues[x]);
      const delta = nr + nc - rowViol[y] - colViol[x];
      if (delta < 0 || (delta === 0 && sideways < sidewaysCap && rng() < 0.03)) {
        if (delta === 0) sideways++;
        total += delta;
        rowViol[y] = nr; colViol[x] = nc;
        if (delta < 0) improved = true;
        if (total < bestTotal) { bestTotal = total; best = Uint8Array.from(g); }
      } else {
        g[idx] ^= 1;
      }
    }
    if (!improved && sideways >= sidewaysCap) break;
    if (!improved) {
      // Random restart perturbation: flip a few cells in violated lines.
      let flipped = 0;
      for (const idx of order) {
        const x = idx % w, y = Math.floor(idx / w);
        if ((rowViol[y] > 0 || colViol[x] > 0) && rng() < 0.08) {
          g[idx] ^= 1; flipped++;
          if (flipped >= 12) break;
        }
      }
      if (!flipped) break;
      for (let y = 0; y < h; y++) {
        for (let xx = 0; xx < w; xx++) buf[xx] = g[y * w + xx];
        rowViol[y] = lineViolation(runsOf(buf, w), rowClues[y]);
      }
      for (let x = 0; x < w; x++) {
        for (let yy = 0; yy < h; yy++) buf[yy] = g[yy * w + x];
        colViol[x] = lineViolation(runsOf(buf, h), colClues[x]);
      }
      total = 0;
      for (const v of rowViol) total += v;
      for (const v of colViol) total += v;
      if (total < bestTotal) { bestTotal = total; best = Uint8Array.from(g); }
    }
  }
  return { grid01: best, violation: bestTotal };
}

// Fast violation helpers (scratch-based) for min-conflicts.
const runsScratch = new Int16Array(512);
const violPrev = new Float64Array(512);
const violCur = new Float64Array(512);

function runsInto(vals01, n, out) {
  let count = 0, run = 0;
  for (let i = 0; i < n; i++) {
    if (vals01[i]) run++;
    else if (run) { out[count++] = run; run = 0; }
  }
  if (run) out[count++] = run;
  return count;
}

const violCache = new Map();
function lineViolationFast(vals01, n, clue) {
  const a = runsInto(vals01, n, runsScratch);
  let cacheKey = clue.join(',') + '|';
  for (let i = 0; i < a; i++) cacheKey += runsScratch[i] + ',';
  const hit = violCache.get(cacheKey);
  if (hit !== undefined) return hit;
  const b = clue.length;
  let prev = violPrev, cur = violCur;
  prev[0] = 0;
  for (let j = 1; j <= b; j++) prev[j] = prev[j - 1] + clue[j - 1];
  for (let i = 1; i <= a; i++) {
    cur[0] = prev[0] + runsScratch[i - 1];
    for (let j = 1; j <= b; j++) {
      cur[j] = Math.min(
        prev[j] + runsScratch[i - 1],
        cur[j - 1] + clue[j - 1],
        prev[j - 1] + Math.abs(runsScratch[i - 1] - clue[j - 1]),
      );
    }
    const tmp = prev; prev = cur; cur = tmp;
  }
  if (violCache.size >= 120000) violCache.clear();
  violCache.set(cacheKey, prev[b]);
  return prev[b];
}

// Min-conflicts local search: repeatedly pick a violated line and flip the
// cell that most reduces total violation (belief disagreement breaks ties),
// with random walk, tabu tenure, and perturbation restarts. Deterministic
// under the given seed except for the wall-clock deadline.
export function minConflicts(g01, w, h, rowClues, colClues, beliefsL, seed, deadlineMs, stepBudget = Infinity) {
  const g = Uint8Array.from(g01);
  const rng = mulberry32((seed ^ 0x51ab3) >>> 0);
  const buf = new Uint8Array(Math.max(w, h));
  const rowViol = new Float64Array(h);
  const colViol = new Float64Array(w);
  function computeViols() {
    let total = 0;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) buf[x] = g[y * w + x];
      rowViol[y] = lineViolationFast(buf, w, rowClues[y]);
      total += rowViol[y];
    }
    for (let x = 0; x < w; x++) {
      for (let y = 0; y < h; y++) buf[y] = g[y * w + x];
      colViol[x] = lineViolationFast(buf, h, colClues[x]);
      total += colViol[x];
    }
    return total;
  }
  let total = computeViols();
  let best = Uint8Array.from(g);
  let bestTotal = total;
  const tabu = new Int32Array(w * h);
  const pen = (idx, val) => (beliefsL ? (val ? Math.max(0, -beliefsL[idx]) : Math.max(0, beliefsL[idx])) : 0);
  function lineCandidates(line) {
    const n = line < h ? w : h;
    const clue = line < h ? rowClues[line] : colClues[line - h];
    const idxOf = (pos) => (line < h ? line * w + pos : pos * w + (line - h));
    const runs = [];
    let runStart = -1;
    for (let pos = 0; pos < n; pos++) {
      const v = g[idxOf(pos)];
      if (v && runStart < 0) runStart = pos;
      else if (!v && runStart >= 0) { runs.push([runStart, pos - runStart]); runStart = -1; }
    }
    if (runStart >= 0) runs.push([runStart, n - runStart]);
    const a = runs.length, b = clue.length;
    const dp = [];
    for (let i = 0; i <= a; i++) dp.push(new Float64Array(b + 1));
    for (let j = 1; j <= b; j++) dp[0][j] = dp[0][j - 1] + clue[j - 1];
    for (let i = 1; i <= a; i++) {
      dp[i][0] = dp[i - 1][0] + runs[i - 1][1];
      for (let j = 1; j <= b; j++) {
        dp[i][j] = Math.min(
          dp[i - 1][j] + runs[i - 1][1],
          dp[i][j - 1] + clue[j - 1],
          dp[i - 1][j - 1] + Math.abs(runs[i - 1][1] - clue[j - 1]),
        );
      }
    }
    const cand = new Set();
    const addRun = (r, pad) => {
      for (let pos = Math.max(0, r[0] - pad); pos < Math.min(n, r[0] + r[1] + pad); pos++) cand.add(pos);
    };
    let i = a, j = b;
    while (i > 0 || j > 0) {
      if (i > 0 && j > 0 && dp[i][j] === dp[i - 1][j - 1] + Math.abs(runs[i - 1][1] - clue[j - 1])) {
        if (runs[i - 1][1] !== clue[j - 1]) addRun(runs[i - 1], 2);
        i--; j--;
      } else if (i > 0 && dp[i][j] === dp[i - 1][j] + runs[i - 1][1]) {
        addRun(runs[i - 1], 1);
        i--;
      } else if (j > 0) {
        const gapStart = i > 0 ? runs[i - 1][0] + runs[i - 1][1] : 0;
        const gapEnd = i < a ? runs[i][0] : n;
        for (let pos = gapStart; pos < gapEnd; pos++) cand.add(pos);
        j--;
      } else break;
    }
    if (beliefsL) {
      for (let pos = 0; pos < n; pos++) if (Math.abs(beliefsL[idxOf(pos)]) < 1.5) cand.add(pos);
    }
    let arr = [...cand];
    if (arr.length > 44) {
      if (beliefsL) arr.sort((p1, p2) => Math.abs(beliefsL[idxOf(p1)]) - Math.abs(beliefsL[idxOf(p2)]));
      arr = arr.slice(0, 44);
    }
    return arr.length ? arr : Array.from({ length: n }, (_, k) => k);
  }
  function flipEval(idx) {
    const x = idx % w, y = Math.floor(idx / w);
    g[idx] ^= 1;
    for (let xx = 0; xx < w; xx++) buf[xx] = g[y * w + xx];
    const nr = lineViolationFast(buf, w, rowClues[y]);
    for (let yy = 0; yy < h; yy++) buf[yy] = g[yy * w + x];
    const nc = lineViolationFast(buf, h, colClues[x]);
    g[idx] ^= 1;
    const dv = nr + nc - rowViol[y] - colViol[x];
    const db = pen(idx, g[idx] ^ 1) - pen(idx, g[idx]);
    return { cost: dv * 100 + db * 2, dv, nr, nc };
  }
  let steps = 0, sinceBest = 0, restarts = 0, lastScanStep = -100000;
  if (bestTotal <= 25) sinceBest = 400; // near-solution: scan escapes early
  let anneal = false, temp = 1.6, sinceBestA = 0;
  while (total > 0) {
    if (steps >= stepBudget) break;
    if ((steps & 127) === 0 && Date.now() > deadlineMs) break;
    if (!anneal && restarts >= 2) anneal = true;
    if (anneal) {
      // Simulated annealing: random violated line, best of 3 random cells,
      // accept worsening flips with exp(-delta/T); reheat on stagnation.
      let line = -1;
      for (let t = 0; t < 24 && line < 0; t++) {
        const cand = Math.floor(rng() * (h + w));
        if ((cand < h ? rowViol[cand] : colViol[cand - h]) > 0) line = cand;
      }
      if (line < 0) break;
      const n = line < h ? w : h;
      let bestIdx = -1, bestEv = null;
      for (let t = 0; t < 3; t++) {
        const pos = Math.floor(rng() * n);
        const idx = line < h ? line * w + pos : pos * w + (line - h);
        const ev = flipEval(idx);
        if (!bestEv || ev.cost < bestEv.cost) { bestIdx = idx; bestEv = ev; }
      }
      const delta = bestEv.dv;
      if (delta <= 0 || rng() < Math.exp(-delta / temp)) {
        const bx = bestIdx % w, by = Math.floor(bestIdx / w);
        g[bestIdx] ^= 1;
        total += delta;
        rowViol[by] = bestEv.nr;
        colViol[bx] = bestEv.nc;
        steps++;
        if (total < bestTotal) { bestTotal = total; best = Uint8Array.from(g); sinceBestA = 0; }
        else sinceBestA++;
      } else {
        steps++;
        sinceBestA++;
      }
      temp = Math.max(0.02, temp * 0.9996);
      if (sinceBestA > 4000) { temp = 1.2; sinceBestA = 0; }
      continue;
    }
    // Most violated line (reservoir tie-break).
    let line = -1, lineViol = 0;
    for (let y = 0; y < h; y++) {
      if (rowViol[y] > lineViol || (rowViol[y] === lineViol && rowViol[y] > 0 && rng() < 0.3)) {
        line = y; lineViol = rowViol[y];
      }
    }
    for (let x = 0; x < w; x++) {
      if (colViol[x] > lineViol || (colViol[x] === lineViol && colViol[x] > 0 && rng() < 0.3)) {
        line = h + x; lineViol = colViol[x];
      }
    }
    if (line < 0) break;
    const n = line < h ? w : h;
    let bestIdx = -1, bestCost = Infinity, bestDv = 0, bestNr = 0, bestNc = 0;
    if (rng() < 0.08) {
      const pos = Math.floor(rng() * n);
      bestIdx = line < h ? line * w + pos : pos * w + (line - h);
      const ev = flipEval(bestIdx);
      bestCost = ev.cost; bestDv = ev.dv; bestNr = ev.nr; bestNc = ev.nc;
    } else {
      for (const pos of lineCandidates(line)) {
        const idx = line < h ? line * w + pos : pos * w + (line - h);
        const ev = flipEval(idx);
        if (tabu[idx] > steps && total + ev.dv >= bestTotal) continue;
        if (ev.cost < bestCost - 1e-9 || (Math.abs(ev.cost - bestCost) <= 1e-9 && rng() < 0.2)) {
          bestIdx = idx; bestCost = ev.cost; bestDv = ev.dv; bestNr = ev.nr; bestNc = ev.nc;
        }
      }
      if (bestIdx < 0) {
        const pos = Math.floor(rng() * n);
        bestIdx = line < h ? line * w + pos : pos * w + (line - h);
        const ev = flipEval(bestIdx);
        bestDv = ev.dv; bestNr = ev.nr; bestNc = ev.nc;
      }
    }
    const bx = bestIdx % w, by = Math.floor(bestIdx / w);
    g[bestIdx] ^= 1;
    total += bestDv;
    rowViol[by] = bestNr;
    colViol[bx] = bestNc;
    tabu[bestIdx] = steps + 7 + Math.floor(rng() * 10);
    steps++;
    if (total < bestTotal) {
      bestTotal = total;
      best = Uint8Array.from(g);
      sinceBest = 0;
    } else {
      sinceBest++;
    }
    if (sinceBest > 150 && total > 0 && total <= 80 && steps - lastScanStep >= 300) {
      lastScanStep = steps;
      // Pair-flip escape: no single flip improves, so try flipping pairs of
      // cells in violated lines (least-confident cells first).
      const candSet = new Set();
      for (let y = 0; y < h; y++) if (rowViol[y] > 0) for (let x = 0; x < w; x++) candSet.add(y * w + x);
      for (let x = 0; x < w; x++) if (colViol[x] > 0) for (let y = 0; y < h; y++) candSet.add(y * w + x);
      let cand = [...candSet];
      cand = cand
        .map((idx) => ({ idx, cost: flipEval(idx).cost }))
        .sort((a, b) => a.cost - b.cost)
        .slice(0, 220)
        .map((o) => o.idx);
      let pairA = -1, pairB = -1, pairDelta = 0;
      const affRows = new Set(), affCols = new Set();
      for (let i = 0; i < cand.length && pairDelta >= 0; i++) {
        for (let j = i + 1; j < cand.length; j++) {
          const a = cand[i], b = cand[j];
          affRows.clear(); affCols.clear();
          affRows.add(Math.floor(a / w)); affRows.add(Math.floor(b / w));
          affCols.add(a % w); affCols.add(b % w);
          let oldSum = 0;
          for (const y of affRows) oldSum += rowViol[y];
          for (const x of affCols) oldSum += colViol[x];
          g[a] ^= 1; g[b] ^= 1;
          let newSum = 0;
          for (const y of affRows) {
            for (let x = 0; x < w; x++) buf[x] = g[y * w + x];
            newSum += lineViolationFast(buf, w, rowClues[y]);
          }
          for (const x of affCols) {
            for (let y = 0; y < h; y++) buf[y] = g[y * w + x];
            newSum += lineViolationFast(buf, h, colClues[x]);
          }
          g[a] ^= 1; g[b] ^= 1;
          const delta = newSum - oldSum;
          if (delta < pairDelta) { pairDelta = delta; pairA = a; pairB = b; if (delta <= -2) break; }
        }
      }
      if (pairA >= 0) {
        g[pairA] ^= 1; g[pairB] ^= 1;
        total = computeViols();
        tabu[pairA] = steps + 10; tabu[pairB] = steps + 10;
        steps++;
        if (total < bestTotal) { bestTotal = total; best = Uint8Array.from(g); }
        sinceBest = 0;
        continue;
      }
      if (total <= 25) {
      // Segment-flip escape: flip a contiguous run of cells in a violated
      // line (captures run shifts/merges/splits that pairs cannot).
      let segLine = -1, segStart = -1, segLen = 0, segCost = 0;
      const violatedLines = [];
      for (let y = 0; y < h; y++) if (rowViol[y] > 0) violatedLines.push(y);
      for (let x = 0; x < w; x++) if (colViol[x] > 0) violatedLines.push(h + x);
      for (const line of violatedLines) {
        const n = line < h ? w : h;
        for (let start = 0; start < n; start++) {
          for (let len = 2; len <= 8 && start + len <= n; len++) {
            const rows = new Set(), cols = new Set();
            let beliefDelta = 0;
            for (let k = 0; k < len; k++) {
              const idx = line < h ? line * w + start + k : (start + k) * w + (line - h);
              rows.add(Math.floor(idx / w)); cols.add(idx % w);
              beliefDelta += pen(idx, g[idx] ^ 1) - pen(idx, g[idx]);
              g[idx] ^= 1;
            }
            let oldSum = 0, newSum = 0;
            for (const y of rows) oldSum += rowViol[y];
            for (const x of cols) oldSum += colViol[x];
            for (const y of rows) {
              for (let x = 0; x < w; x++) buf[x] = g[y * w + x];
              newSum += lineViolationFast(buf, w, rowClues[y]);
            }
            for (const x of cols) {
              for (let y = 0; y < h; y++) buf[y] = g[y * w + x];
              newSum += lineViolationFast(buf, h, colClues[x]);
            }
            for (let k = 0; k < len; k++) {
              const idx = line < h ? line * w + start + k : (start + k) * w + (line - h);
              g[idx] ^= 1;
            }
            const cost = (newSum - oldSum) * 100 + beliefDelta * 2;
            if (cost < segCost) { segCost = cost; segLine = line; segStart = start; segLen = len; }
          }
        }
      }
      if (segLine >= 0) {
        for (let k = 0; k < segLen; k++) {
          const idx = segLine < h ? segLine * w + segStart + k : (segStart + k) * w + (segLine - h);
          g[idx] ^= 1;
          tabu[idx] = steps + 10;
        }
        total = computeViols();
        steps++;
        if (total < bestTotal) { bestTotal = total; best = Uint8Array.from(g); }
        sinceBest = 0;
        continue;
      }
      }
      sinceBest = 250; // avoid re-running the pair/segment scan immediately
    }
    if (sinceBest > 900 && total > 0) {
      restarts++;
      sinceBest = 0;
      if (restarts % 3 === 0) {
        g.set(g01);
        const flips = Math.max(4, Math.round(w * h * 0.02));
        for (let i = 0; i < flips; i++) g[Math.floor(rng() * w * h)] ^= 1;
      } else {
        // Targeted perturbation: flip least-confident cells in violated lines.
        const candSet = new Set();
        for (let y = 0; y < h; y++) if (rowViol[y] > 0) for (let x = 0; x < w; x++) candSet.add(y * w + x);
        for (let x = 0; x < w; x++) if (colViol[x] > 0) for (let y = 0; y < h; y++) candSet.add(y * w + x);
        let cand = [...candSet];
        if (beliefsL) cand.sort((a, b) => Math.abs(beliefsL[a]) - Math.abs(beliefsL[b]));
        const flips = clamp(bestTotal * 2, 2, 14);
        for (let i = 0; i < Math.min(flips, cand.length); i++) {
          const idx = cand[Math.floor(rng() * Math.min(cand.length, flips * 3))];
          g[idx] ^= 1;
        }
      }
      total = computeViols();
      tabu.fill(0);
      if (total < bestTotal) { bestTotal = total; best = Uint8Array.from(g); }
    }
  }
  return { grid01: best, violation: bestTotal, steps, restarts };
}

export function solvePuzzle(w, h, rowClues, colClues, opts = {}) {
  const t0 = Date.now();
  const area = w * h;
  const nodeBudget = opts.nodeBudget ?? budgetForArea(area);
  const deadlineMs = opts.deadlineMs ?? t0 + 30000;
  const seed = opts.seed ?? hashSeed(w + 'x' + h + ':' + JSON.stringify(rowClues) + ':' + JSON.stringify(colClues));
  const solver = createSolver(w, h, rowClues, colClues, seed);
  const failed = new Set();
  const buf = new Int8Array(Math.max(w, h));
  let solution = null;
  let status = 'exhausted';
  const climbReserve = clamp(Math.round(area * 1.2), 700, 5000);
  let dfsDeadline = deadlineMs - climbReserve;
  let beliefsL = null;
  let lastBeliefKnown = -1;
  let beliefRefreshes = 0;
  let lastRefreshNode = 0;
  let refreshEnabled = true;
  let plainDfsT0 = 0;
  const diag = { bpMs: 0, mcMs: 0, dfsMs: 0, mc2Ms: 0, mcSteps: 0 };
  let mcBest = null; // {grid01, violation} from the pre-DFS min-conflicts phase
  const beliefRefreshGap = Math.max(60, Math.round(area * 0.06));

  function chooseBranchLine() {
    let bestLine = -1, bestLog = Infinity, bestAmb = Infinity, bestPri = Infinity;
    for (let line = 0; line < h + w; line++) {
      const a = solver.lastAnalysis[line];
      if (!a || a.ambiguous === 0) continue;
      const pri = solver.linePriority ? solver.linePriority[line] : line;
      if (
        a.placementsLog < bestLog - 1e-9 ||
        (Math.abs(a.placementsLog - bestLog) <= 1e-9 && (a.ambiguous < bestAmb ||
          (a.ambiguous === bestAmb && pri < bestPri)))
      ) {
        bestLine = line; bestLog = a.placementsLog; bestAmb = a.ambiguous; bestPri = pri;
      }
    }
    return bestLine;
  }

  function dfs(queueInit, depth = 0) {
    solver.nodes++;
    if (solver.nodes > nodeBudget) { const e = new Error('node budget'); e.code = 'BUDGET'; throw e; }
    if (solver.nodes > (solver.nodeCap ?? Infinity)) { const e = new Error('node slice'); e.code = 'SLICE'; throw e; }
    if ((solver.nodes & 63) === 0 && Date.now() > dfsDeadline) {
      const e = new Error('deadline'); e.code = 'TIMEOUT'; throw e;
    }
    if (!solver.propagate(queueInit)) return false;
    if (depth <= 2 && solver.knownCount < area && Date.now() < dfsDeadline - 500) {
      // Singleton-consistency shaving: probe ambiguous cells; a value that
      // propagates to contradiction forces the opposite value.
      const candMap = new Map();
      for (let line = 0; line < h + w; line++) {
        const a = solver.lastAnalysis[line];
        if (!a) continue;
        const n = solver.lineLength(line);
        for (let pos = 0; pos < n; pos++) {
          const idx = solver.cellIndex(line, pos);
          if (solver.grid[idx] !== 0) continue;
          const pr = a.prob[pos];
          if (pr < 0.15 || pr > 0.85) continue;
          const score = Math.abs(pr - 0.5);
          if (!candMap.has(idx) || score < candMap.get(idx)) candMap.set(idx, score);
        }
      }
      const cands = [...candMap.entries()].sort((a, b) => a[1] - b[1]).slice(0, 24).map((e) => e[0]);
      for (const idx of cands) {
        if (solver.grid[idx] !== 0) continue;
        if (Date.now() > dfsDeadline - 300) break;
        const rowLine = Math.floor(idx / w), colLine = h + (idx % w);
        const cp = solver.trailLength();
        solver.setCell(idx, 1);
        const okF = solver.propagate([rowLine, colLine]);
        let affected = solver.undoTo(cp);
        solver.propagate([...affected]);
        solver.setCell(idx, -1);
        const okE = solver.propagate([rowLine, colLine]);
        affected = solver.undoTo(cp);
        solver.propagate([...affected]);
        if (!okF && !okE) return false;
        if (!okF || !okE) {
          solver.setCell(idx, okF ? 1 : -1);
          if (!solver.propagate([rowLine, colLine])) return false;
          if (solver.knownCount === area) break;
        }
      }
    }
    if (
      beliefsL && refreshEnabled && beliefRefreshes < 3 && solver.nodes - lastRefreshNode >= 3000 &&
      solver.knownCount - lastBeliefKnown >= beliefRefreshGap &&
      Date.now() < dfsDeadline - 1500
    ) {
      const bp = computeBeliefs(w, h, rowClues, colClues, solver.grid, 40, 0.7, dfsDeadline - 800);
      beliefRefreshes++;
      lastRefreshNode = solver.nodes;
      if (bp) { beliefsL = bp.L; lastBeliefKnown = solver.knownCount; }
    }
    if (solver.knownCount === area) {
      if (verifyGrid(solver.grid, w, h, rowClues, colClues)) {
        solution = Int8Array.from(solver.grid);
        return true;
      }
      return false;
    }
    if (solver.knownCount > solver.bestKnown) {
      solver.bestKnown = solver.knownCount;
      solver.bestGrid = Int8Array.from(solver.grid);
    }
    const key = solver.hash1 + '_' + solver.hash2;
    if (failed.has(key)) return false;

    const line = chooseBranchLine();
    if (line < 0) return false; // no ambiguous line but incomplete: contradiction slipped through
    const analysis = solver.lastAnalysis[line];
    const n = solver.lineVals(line, buf);
    const clue = solver.lineClue(line);

    let placements = null;
    if (Math.exp(Math.min(analysis.placementsLog, 700)) <= CONFIG.PLACEMENT_BRANCH_MAX) {
      placements = enumeratePlacements(buf, n, clue, CONFIG.PLACEMENT_ENUM_CAP);
      if (placements && placements.length > 1) {
        const scored = placements.map((p) => {
          let score = 0;
          for (let i = 0; i < n; i++) {
            if (buf[i] !== 0) continue;
            const pr = clamp(analysis.prob[i], 0.01, 0.99);
            score += p[i] === 1 ? Math.log(pr) : Math.log(1 - pr);
          }
          return { p, score };
        });
        scored.sort((a, b) => b.score - a.score);
        placements = scored.map((s) => s.p);
      }
    }

    if (placements && placements.length > 1) {
      let carry = new Set([line]);
      for (const p of placements) {
        const checkpoint = solver.trailLength();
        const queue = new Set(carry);
        queue.add(line);
        for (let pos = 0; pos < n; pos++) {
          const idx = solver.cellIndex(line, pos);
          if (solver.grid[idx] === 0) {
            solver.setCell(idx, p[pos]);
            queue.add(line < h ? h + pos : pos);
          }
        }
        if (dfs([...queue], depth + 1)) return true;
        carry = solver.undoTo(checkpoint);
        carry.add(line);
      }
    } else {
      // Belief-guided whole-line branching: sample placements of the branch
      // line weighted by beliefs and try the most likely ones first. Falls
      // through to cell branching if every sampled placement fails.
      if (beliefsL) {
        const beliefsLine = new Float64Array(n);
        for (let pos = 0; pos < n; pos++) beliefsLine[pos] = beliefsL[solver.cellIndex(line, pos)];
        const sampled = samplePlacements(buf, n, clue, beliefsLine, solver.rng, 32);
        if (sampled.length > 1) {
          let carryS = new Set([line]);
          for (const p of sampled) {
            const checkpoint = solver.trailLength();
            const queue = new Set(carryS);
            queue.add(line);
            for (let pos = 0; pos < n; pos++) {
              const idx = solver.cellIndex(line, pos);
              if (solver.grid[idx] === 0) {
                solver.setCell(idx, p[pos]);
                queue.add(line < h ? h + pos : pos);
              }
            }
            if (dfs([...queue], depth + 1)) return true;
            carryS = solver.undoTo(checkpoint);
            carryS.add(line);
          }
        }
      }
      // Cell branch. With beliefs available, branch on the most confident
      // unknown cell (preferred value first); otherwise on the branch line's
      // most ambiguous cell.
      let idx = -1;
      let first = 1;
      if (beliefsL) {
        let bestAbs = -1, bestPri = Infinity;
        for (let i = 0; i < area; i++) {
          if (solver.grid[i] !== 0) continue;
          const a = Math.abs(beliefsL[i]);
          const pri = solver.cellPriority[i];
          if (a > bestAbs + 1e-9 || (Math.abs(a - bestAbs) <= 1e-9 && pri < bestPri)) {
            bestAbs = a; bestPri = pri; idx = i;
          }
        }
        if (idx >= 0 && bestAbs >= 0.75) first = beliefsL[idx] >= 0 ? 1 : -1;
        else idx = -1;
      }
      if (idx < 0) {
        let bestPos = -1, bestDist = Infinity, bestPri = Infinity;
        for (let pos = 0; pos < n; pos++) {
          if (buf[pos] !== 0) continue;
          const dist = Math.abs(analysis.prob[pos] - 0.5);
          const ci = solver.cellIndex(line, pos);
          const pri = solver.cellPriority[ci];
          if (dist < bestDist - 1e-9 || (Math.abs(dist - bestDist) <= 1e-9 && pri < bestPri)) {
            bestPos = pos; bestDist = dist; bestPri = pri;
          }
        }
        if (bestPos < 0) return false;
        idx = solver.cellIndex(line, bestPos);
        first = analysis.prob[bestPos] >= 0.5 ? 1 : -1;
      }
      const rowLine = Math.floor(idx / w);
      const colLine = h + (idx % w);
      let carry = new Set([rowLine, colLine]);
      for (const val of [first, -first]) {
        const checkpoint = solver.trailLength();
        solver.setCell(idx, val);
        const queue = new Set(carry);
        queue.add(rowLine); queue.add(colLine);
        if (dfs([...queue], depth + 1)) return true;
        carry = solver.undoTo(checkpoint);
        carry.add(rowLine); carry.add(colLine);
      }
    }
    if (failed.size < 300000) failed.add(key);
    return false;
  }

  // Expose trail length + priorities used by dfs closures.
  solver.trailLength = () => solver._trail.length;
  const allLines = [];
  for (let i = 0; i < h + w; i++) allLines.push(i);
  try {
    if (solver.propagate(allLines)) {
      solver.bestKnown = solver.knownCount;
      solver.bestGrid = Int8Array.from(solver.grid);
      if (solver.knownCount === area && verifyGrid(solver.grid, w, h, rowClues, colClues)) {
        solution = Int8Array.from(solver.grid);
        status = 'solved';
      } else {
        if (area >= 400 && Date.now() < dfsDeadline - 600) {
          const bpT0 = Date.now();
          const bp = computeBeliefs(w, h, rowClues, colClues, solver.grid, 70, 0.7, dfsDeadline - 600);
          diag.bpMs = Date.now() - bpT0;
          if (bp) { beliefsL = bp.L; lastBeliefKnown = solver.knownCount; }
        }
        // Phases for large puzzles: min-conflicts <-> exact LNS rounds.
        if (beliefsL && area >= 900) {
          const fillFromBeliefs = () => {
            const g = new Uint8Array(area);
            for (let i = 0; i < area; i++) {
              g[i] = solver.grid[i] === 1 ? 1 : solver.grid[i] === -1 ? 0 : beliefsL[i] >= 0 ? 1 : 0;
            }
            return g;
          };
          let bestComplete = { grid01: fillFromBeliefs(), violation: Infinity };
          bestComplete.violation = gridViolation(bestComplete.grid01, w, h, rowClues, colClues);
          mcBest = bestComplete;
          const baseCheckpoint = solver.trailLength();
          let lnsNodesUsed = 0;
          const LNS_NODE_BUDGET = 180000;
          const runLNS = (g01) => {
            refreshEnabled = false;
            const savedDfsDeadline = dfsDeadline;
            dfsDeadline = Math.max(dfsDeadline, deadlineMs - 1200);
            const buf2 = new Uint8Array(Math.max(w, h));
            const vRows = new Uint8Array(h), vCols = new Uint8Array(w);
            for (let y = 0; y < h; y++) {
              for (let x = 0; x < w; x++) buf2[x] = g01[y * w + x];
              if (lineViolationFast(buf2, w, rowClues[y]) > 0) vRows[y] = 1;
            }
            for (let x = 0; x < w; x++) {
              for (let y = 0; y < h; y++) buf2[y] = g01[y * w + x];
              if (lineViolationFast(buf2, h, colClues[x]) > 0) vCols[x] = 1;
            }
            const thresholds = [2, 3, 5, 8, 12, 20, 1e9];
            for (let iter = 0; iter < thresholds.length; iter++) {
              if (lnsNodesUsed > LNS_NODE_BUDGET) break;
              if (Date.now() > dfsDeadline - 200) break;
              let sliceNodes = 6000;
              while (true) {
                const affected = solver.undoTo(baseCheckpoint);
                const region = new Uint8Array(area);
                for (let y = 0; y < h; y++) if (vRows[y]) for (let x = 0; x < w; x++) region[y * w + x] = 1;
                for (let x = 0; x < w; x++) if (vCols[x]) for (let y = 0; y < h; y++) region[y * w + x] = 1;
                const thr = thresholds[iter];
                for (let i = 0; i < area; i++) {
                  if (Math.abs(beliefsL[i]) < thr) region[i] = 1;
                  // Cells where BP and the MC grid disagree are suspect:
                  // never fix them outside the region.
                  if ((g01[i] === 1) !== (beliefsL[i] >= 0)) region[i] = 1;
                }
                const queue = new Set(affected);
                for (let i = 0; i < area; i++) {
                  if (!region[i] && solver.grid[i] === 0) {
                    solver.setCell(i, g01[i] ? 1 : -1);
                    queue.add(Math.floor(i / w));
                    queue.add(h + (i % w));
                  }
                }
                solver.nodeCap = solver.nodes + sliceNodes;
                const lnsT0 = Date.now();
                const nodesBefore = solver.nodes;
                let threw = null;
                let ok = false;
                try { ok = dfs([...queue]); } catch (e) { threw = e; }
                lnsNodesUsed += solver.nodes - nodesBefore;
                diag.dfsMs += Date.now() - lnsT0;
                if (ok) { status = 'solved-lns'; solver.nodeCap = Infinity; refreshEnabled = true; dfsDeadline = savedDfsDeadline; return true; }
                if (threw) {
                  if (threw.code === 'TIMEOUT') { dfsDeadline = savedDfsDeadline; throw threw; }
                  if (threw.code !== 'SLICE' && threw.code !== 'BUDGET') throw threw;
                  if (sliceNodes < 60000 && lnsNodesUsed <= LNS_NODE_BUDGET && Date.now() < dfsDeadline - 200) { sliceNodes *= 3; continue; }
                }
                break;
              }
            }
            solver.undoTo(baseCheckpoint);
            solver.nodeCap = Infinity;
            refreshEnabled = true;
            dfsDeadline = savedDfsDeadline;
            return false;
          };
          const mcStepBudget = clamp(Math.round(area * 3), 4000, 16000);
          let mcStepsUsed = 0;
          for (let round = 0; round < 4 && !solution && Date.now() < dfsDeadline - 300; round++) {
            const mcT0 = Date.now();
            const stepsThisRound = round === 0
              ? Math.round(mcStepBudget * 0.35)
              : Math.max(500, Math.ceil((mcStepBudget - mcStepsUsed) / (4 - round)));
            const mc = minConflicts(
              bestComplete.grid01, w, h, rowClues, colClues, beliefsL,
              (seed + round * 7919) >>> 0, dfsDeadline, stepsThisRound,
            );
            diag.mcMs += Date.now() - mcT0;
            diag.mcSteps += mc.steps;
            mcStepsUsed += mc.steps;
            if (mc.violation < bestComplete.violation) {
              bestComplete = { grid01: mc.grid01, violation: mc.violation };
            }
            mcBest = bestComplete;
            if (bestComplete.violation === 0) {
              const cand = new Int8Array(area);
              for (let i = 0; i < area; i++) cand[i] = bestComplete.grid01[i] ? 1 : -1;
              if (verifyGrid(cand, w, h, rowClues, colClues)) {
                solution = cand;
                status = 'solved-mc';
              }
              break;
            }
            if (bestComplete.violation <= 60 && Date.now() < deadlineMs - 1500) {
              if (runLNS(bestComplete.grid01)) break;
              if (solver.bestGrid) {
                const cand01 = new Uint8Array(area);
                for (let i = 0; i < area; i++) {
                  cand01[i] = solver.bestGrid[i] === 1 ? 1 : solver.bestGrid[i] === -1 ? 0 : beliefsL[i] >= 0 ? 1 : 0;
                }
                const v = gridViolation(cand01, w, h, rowClues, colClues);
                if (v < bestComplete.violation) {
                  bestComplete = { grid01: cand01, violation: v };
                  mcBest = bestComplete;
                }
              }
            }
            if (bestComplete.violation > 90 && round >= 2) break;
          }
        }
        if (!solution) {
          if (Date.now() > dfsDeadline) {
            status = 'timeout';
          } else {
            plainDfsT0 = Date.now();
            solver.nodeCap = solver.nodes + (area >= 3600 ? 70000 : 50000);
            let okDfs = false;
            try { okDfs = dfs(allLines); } catch (e) {
              if (e.code !== 'SLICE') throw e;
              status = 'timeout';
            }
            solver.nodeCap = Infinity;
            diag.dfsMs += Date.now() - plainDfsT0;
            plainDfsT0 = 0;
            if (okDfs) status = 'solved';
          }
        }
      }
    }
  } catch (e) {
    if (plainDfsT0) { diag.dfsMs += Date.now() - plainDfsT0; plainDfsT0 = 0; }
    if (e.code === 'BUDGET') status = 'budget';
    else if (e.code === 'TIMEOUT') status = 'timeout';
    else throw e;
  }

  let outGrid;
  let solved = false;
  let violation = 0;
  if (solution) {
    outGrid = solution;
    solved = true;
  } else {
    // Best-effort: probability fill from the deepest partial grid, then hill-climb.
    const base = solver.bestGrid ?? new Int8Array(area);
    const g01 = new Uint8Array(area);
    const bpBest = computeBeliefs(w, h, rowClues, colClues, base, 60, 0.7, deadlineMs - 800);
    const fillBeliefs = bpBest && bpBest.roundsUsed > 0 ? bpBest.L : beliefsL;
    if (fillBeliefs) {
      for (let i = 0; i < area; i++) {
        g01[i] = base[i] === 1 ? 1 : base[i] === -1 ? 0 : fillBeliefs[i] >= 0 ? 1 : 0;
      }
    } else {
    const rowProb = [];
    const colProb = [];
    const tmp = new Int8Array(Math.max(w, h));
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) tmp[x] = base[y * w + x];
      const a = analyzeLine(tmp, w, rowClues[y]);
      rowProb.push(a.contradiction ? null : a.prob);
    }
    for (let x = 0; x < w; x++) {
      for (let y = 0; y < h; y++) tmp[y] = base[y * w + x];
      const a = analyzeLine(tmp, h, colClues[x]);
      colProb.push(a.contradiction ? null : a.prob);
    }
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const idx = y * w + x;
        if (base[idx] === 1) g01[idx] = 1;
        else if (base[idx] === -1) g01[idx] = 0;
        else {
          let sum = 0, cnt = 0;
          if (rowProb[y]) { sum += rowProb[y][x]; cnt++; }
          if (colProb[x]) { sum += colProb[x][y]; cnt++; }
          g01[idx] = cnt && sum / cnt > 0.5 ? 1 : 0;
        }
      }
    }
    }
    if (mcBest && mcBest.violation < gridViolation(g01, w, h, rowClues, colClues)) {
      g01.set(mcBest.grid01);
    }
    const mc2T0 = Date.now();
    const climbed = minConflicts(g01, w, h, rowClues, colClues, fillBeliefs, seed ^ 0x77, deadlineMs, clamp(Math.round(area * 4), 4000, 20000));
    diag.mc2Ms = Date.now() - mc2T0;
    diag.mcSteps += climbed.steps;
    if (mcBest && mcBest.violation < climbed.violation) {
      climbed.grid01 = mcBest.grid01;
      climbed.violation = mcBest.violation;
    }
    violation = climbed.violation;
    outGrid = new Int8Array(area);
    for (let i = 0; i < area; i++) outGrid[i] = climbed.grid01[i] ? 1 : -1;
    if (violation === 0 && verifyGrid(outGrid, w, h, rowClues, colClues)) {
      solved = true;
      status = 'solved-repair';
    }
  }
  const verified = solved && verifyGrid(outGrid, w, h, rowClues, colClues);
  return {
    grid: outGrid,
    solved: verified,
    status,
    nodes: solver.nodes,
    ms: Date.now() - t0,
    bestKnown: solver.bestKnown,
    violation,
    area,
    diag,
  };
}

// ------------------------------------------------------------------ parser
// Accepts: header "W H" (or single N for square), then H row-clue lines and
// W column-clue lines. Clue lines may be plain ("1 2 4"), comma separated,
// count-prefixed ("3 1 2 4"), or empty ("0", "-", blank). Orientation is
// validated by clue-length fits and equal row/column filled totals.

function parseClueLine(line) {
  const t = line.trim();
  if (t === '' || t === '-') return { tokens: [], empty: true };
  const tokens = (t.match(/-?\d+/g) || []).map((s) => parseInt(s, 10));
  return { tokens, empty: false };
}

function clueFits(clue, len) {
  if (!clue.length) return true;
  let sum = 0;
  for (const c of clue) { if (c <= 0) return false; sum += c; }
  return sum + clue.length - 1 <= len;
}

function interpretClues(lines, w, h) {
  const parsed = lines.map(parseClueLine);
  // Global count-prefix detection: every non-empty line starts with its
  // remaining token count (a lone "0" also matches: 0 remaining).
  let countMode = parsed.length > 0;
  for (const p of parsed) {
    if (p.empty) continue;
    if (!(p.tokens.length >= 1 && p.tokens[0] === p.tokens.length - 1)) { countMode = false; break; }
  }
  const clues = parsed.map((p, i) => {
    if (p.empty) return [];
    const lineLen = i < h ? w : h;
    let clue;
    if (countMode) clue = p.tokens.slice(1).filter((v) => v > 0);
    else {
      clue = p.tokens.filter((v) => v > 0);
      // Per-line fallback: count prefix that makes an otherwise impossible clue fit.
      if (!clueFits(clue, lineLen) && p.tokens[0] === p.tokens.length - 1) {
        clue = p.tokens.slice(1).filter((v) => v > 0);
      }
    }
    return clue;
  });
  return clues;
}

function candidateScore(clues, w, h) {
  if (clues.length !== h + w) return -Infinity;
  const rows = clues.slice(0, h);
  const cols = clues.slice(h);
  let score = 0;
  let rowSum = 0, colSum = 0;
  for (const c of rows) { if (!clueFits(c, w)) return -Infinity; rowSum += c.reduce((a, b) => a + b, 0); }
  for (const c of cols) { if (!clueFits(c, h)) return -Infinity; colSum += c.reduce((a, b) => a + b, 0); }
  if (rowSum === colSum) score += 100;
  else score -= Math.abs(rowSum - colSum);
  return score;
}

export function parsePuzzleText(text) {
  const rawLines = text.split(/\r?\n/);
  // Drop pure label lines (letters, no digits, not a bare "-").
  const lines = rawLines.filter((l) => {
    const t = l.trim();
    if (t === '' || t === '-') return true;
    if (/[A-Za-z]/.test(t) && !/\d/.test(t)) return false;
    return true;
  });
  // Trim leading/trailing blanks.
  while (lines.length && lines[0].trim() === '') lines.shift();
  while (lines.length && lines[lines.length - 1].trim() === '') lines.pop();
  if (!lines.length) throw new Error('empty puzzle file');

  const headerNums = (lines[0].match(/-?\d+/g) || []).map((s) => parseInt(s, 10));
  if (!headerNums.length) throw new Error('no header numbers in puzzle file');
  // Header variants: "W H" on one line, a single N (square), or W and H on
  // separate lines.
  const headerVariants = [{ nums: headerNums, rest: lines.slice(1) }];
  if (headerNums.length === 1 && lines.length > 1) {
    const second = (lines[1].match(/-?\d+/g) || []).map((s) => parseInt(s, 10));
    if (second.length === 1) headerVariants.push({ nums: [headerNums[0], second[0]], rest: lines.slice(2) });
  }
  let best = null;
  for (const hv of headerVariants) {
    const orientations = [];
    if (hv.nums.length >= 2) {
      orientations.push([hv.nums[0], hv.nums[1]]);
      if (hv.nums[0] !== hv.nums[1]) orientations.push([hv.nums[1], hv.nums[0]]);
    } else {
      orientations.push([hv.nums[0], hv.nums[0]]);
    }
    const variants = [
      hv.rest.filter((l) => l.trim() !== ''),
      hv.rest, // blanks count as empty clues
    ];
    for (const [w, h] of orientations) {
      for (const variant of variants) {
        if (variant.length !== h + w) continue;
        const clues = interpretClues(variant, w, h);
        const score = candidateScore(clues, w, h);
        const orientBonus = w === orientations[0][0] && h === orientations[0][1] ? 1 : 0;
        const total = score + orientBonus;
        if (score > -Infinity && (!best || total > best.total)) {
          best = { w, h, rowClues: clues.slice(0, h), colClues: clues.slice(h), total };
        }
      }
    }
  }
  if (best) return { w: best.w, h: best.h, rowClues: best.rowClues, colClues: best.colClues };
  // Fallback: brief order (width height), pad/truncate clue lines.
  const fbNums = headerVariants[headerVariants.length - 1].nums;
  const [w, h] = fbNums.length >= 2 ? [fbNums[0], fbNums[1]] : [fbNums[0], fbNums[0]];
  const variant = headerVariants[headerVariants.length - 1].rest.filter((l) => l.trim() !== '');
  const clues = interpretClues(variant, w, h);
  while (clues.length < h + w) clues.push([]);
  return { w, h, rowClues: clues.slice(0, h), colClues: clues.slice(h, h + w) };
}

export function gridToText(grid, w, h) {
  const rows = [];
  for (let y = 0; y < h; y++) {
    let row = '';
    for (let x = 0; x < w; x++) row += grid[y * w + x] === 1 ? CONFIG.FILLED : CONFIG.EMPTY;
    rows.push(row);
  }
  return rows.join('\n') + '\n';
}

// ---------------------------------------------------------------------- IO

function instanceIdFor(filePath) {
  const base = path.basename(filePath);
  if (base === 'puzzle.txt') return path.basename(path.dirname(filePath)) || 'puzzle';
  return base.replace(/\.[^.]*$/, '');
}

function discoverFromDir(dir, out) {
  if (!fs.existsSync(dir)) return;
  const direct = path.join(dir, 'puzzle.txt');
  if (fs.existsSync(direct)) out.push({ id: instanceIdFor(direct) === path.basename(dir) ? path.basename(dir) : instanceIdFor(direct), file: direct });
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    if (!entry.isDirectory()) continue;
    const p = path.join(dir, entry.name, 'puzzle.txt');
    if (fs.existsSync(p)) out.push({ id: entry.name, file: p });
  }
}

function discoverInstances(argvPaths) {
  const out = [];
  if (argvPaths.length) {
    for (const p of argvPaths) {
      const abs = path.resolve(p);
      if (!fs.existsSync(abs)) { console.error('skip missing path:', p); continue; }
      if (fs.statSync(abs).isDirectory()) {
        const before = out.length;
        discoverFromDir(abs, out);
        if (out.length === before) {
          for (const f of fs.readdirSync(abs).filter((f) => f.endsWith('.txt')).sort()) {
            out.push({ id: instanceIdFor(path.join(abs, f)), file: path.join(abs, f) });
          }
        }
      } else {
        out.push({ id: instanceIdFor(abs), file: abs });
      }
    }
    return out;
  }
  if (process.env.INPUT_DIR) { discoverFromDir(path.resolve(process.env.INPUT_DIR), out); return out; }
  discoverFromDir('/input', out);
  if (out.length) return out;
  discoverFromDir(path.resolve('./input'), out);
  if (out.length) return out;
  const single = path.resolve('./puzzle.txt');
  if (fs.existsSync(single)) out.push({ id: 'puzzle', file: single });
  return out;
}

function writeOutputs(id, text, alsoRoot = false) {
  const bases = [];
  if (process.env.OUTPUT_DIR) bases.push(path.resolve(process.env.OUTPUT_DIR));
  else bases.push('/output', path.resolve('./output'));
  let lastErr = null;
  for (const base of bases) {
    try {
      const dir = path.join(base, id);
      fs.mkdirSync(dir, { recursive: true });
      for (const name of CONFIG.OUTPUT_FILES) fs.writeFileSync(path.join(dir, name), text);
      if (alsoRoot) {
        for (const name of CONFIG.OUTPUT_FILES) fs.writeFileSync(path.join(base, name), text);
      }
      return dir;
    } catch (e) {
      lastErr = e;
    }
  }
  throw lastErr;
}

function main() {
  const argvPaths = process.argv.slice(2);
  const instances = discoverInstances(argvPaths);
  if (!instances.length) {
    console.error('no puzzle instances found (looked in argv, /input, ./input, ./puzzle.txt)');
    process.exitCode = 1;
    return;
  }
  const parsed = [];
  for (const inst of instances) {
    try {
      const text = fs.readFileSync(inst.file, 'utf8');
      const p = parsePuzzleText(text);
      parsed.push({ ...inst, ...p, area: p.w * p.h });
    } catch (e) {
      console.error(`[${inst.id}] parse failed: ${e.message}`);
    }
  }
  parsed.sort((a, b) => a.area - b.area || (a.id < b.id ? -1 : 1));
  const totalBudget = Number(process.env.TIME_BUDGET_MS || CONFIG.TOTAL_BUDGET_MS);
  const start = Date.now();
  // Hard global cap: solving must end by solveGlobalDeadline; the last 250 ms
  // of the budget are reserved for writing outputs.
  const solveGlobalDeadline = start + totalBudget - 1200;
  const firstPassDeadline = start + Math.round(totalBudget * 0.85) - 1200;
  const minSlice = (area) => clamp(Math.round(area * 0.9), 600, 6000);
  const weight = (area) => Math.pow(area, 0.7);
  const entries = [];
  parsed.forEach((inst, i) => {
    const now = Date.now();
    const remaining = Math.max(0, firstPassDeadline - now);
    const laterReserve = parsed.slice(i + 1).reduce((sum, q) => sum + minSlice(q.area), 0);
    const sumW = parsed.slice(i).reduce((sum, q) => sum + weight(q.area), 0);
    const softCap = clamp(inst.area * 9, 2000, 30000);
    let slice = sumW > 0 ? (remaining * weight(inst.area)) / sumW : remaining;
    slice = clamp(slice, Math.min(minSlice(inst.area), remaining), softCap);
    slice = Math.min(slice, Math.max(0, remaining - laterReserve));
    if (slice < 150) slice = Math.min(150, remaining);
    const deadlineMs = now + slice;
    let result;
    try {
      result = solvePuzzle(inst.w, inst.h, inst.rowClues, inst.colClues, { deadlineMs });
    } catch (e) {
      console.error(`[${inst.id}] solver error: ${e.message}; writing line-solve fallback`);
      const line = lineSolveOnly(inst.w, inst.h, inst.rowClues, inst.colClues);
      result = { grid: line.grid, solved: false, status: 'fallback', nodes: 0, ms: Date.now() - now, violation: -1, diag: {} };
    }
    entries.push({ inst, result });
    const text = gridToText(result.grid, inst.w, inst.h);
    const dir = writeOutputs(inst.id, text, parsed.length === 1);
    const d = result.diag || {};
    console.error(
      `[${inst.id}] ${inst.w}x${inst.h} status=${result.status} solved=${result.solved} ` +
      `nodes=${result.nodes} ms=${result.ms} violation=${result.violation} ` +
      `bp=${d.bpMs ?? 0} mc=${d.mcMs ?? 0} dfs=${d.dfsMs ?? 0} mc2=${d.mc2Ms ?? 0} -> ${dir}`,
    );
  });
  // Retry pass: spend leftover budget on unsolved puzzles with fresh seeds.
  for (let attempt = 1; attempt <= 2; attempt++) {
    const unsolved = entries.filter((e) => !e.result.solved).sort((a, b) => a.result.violation - b.result.violation);
    if (!unsolved.length) break;
    for (const entry of unsolved) {
      const remaining = solveGlobalDeadline - Date.now();
      if (remaining < 800) break;
      const slice = Math.min(remaining, Math.max(6000, remaining / unsolved.length));
      const seed = (hashSeed(entry.inst.id) + attempt * 100003) >>> 0;
      let result2;
      try {
        result2 = solvePuzzle(entry.inst.w, entry.inst.h, entry.inst.rowClues, entry.inst.colClues, {
          deadlineMs: Date.now() + slice,
          seed,
        });
      } catch (e) {
        console.error(`[${entry.inst.id}] retry error: ${e.message}`);
        continue;
      }
      const improved = result2.solved || result2.violation < entry.result.violation;
      console.error(
        `[${entry.inst.id}] retry${attempt} status=${result2.status} solved=${result2.solved} ` +
        `ms=${result2.ms} violation=${result2.violation} improved=${improved}`,
      );
      if (improved) {
        entry.result = result2;
        writeOutputs(entry.inst.id, gridToText(result2.grid, entry.inst.w, entry.inst.h), parsed.length === 1);
      }
    }
  }
  console.error(`total ms=${Date.now() - start} puzzles=${parsed.length} budgetMs=${totalBudget}`);
}

const isMain = process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href;
if (isMain) main();
