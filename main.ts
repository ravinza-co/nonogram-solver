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
  TOTAL_WORK: 30000,
  OUTPUT_FILES: ['solution.txt', 'grid.txt', 'answer.txt'],
  PLACEMENT_BRANCH_MAX: 48,
  PLACEMENT_ENUM_CAP: 4096,
};

// Deterministic work clock: every budget in this file is a WORK budget, not
// a time budget. Hot loops add calibrated micro-units to WORK (roughly:
// 1000 micro-units = 1 ms of CPU on the calibration machine), and workNow()
// reads the counter. Two runs of the same input therefore make identical
// cutoff decisions and produce byte-identical output, on any machine.
let WORK = 0;
const WORK_SCALE = 1 / 1000;
export function workNow() {
  return WORK * WORK_SCALE;
}
export function addWork(micro) {
  WORK += micro;
}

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
  return clamp(Math.round(area * 30), 4000, 600000);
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

const keyScratch = new Uint8Array(512);

// vals: Int8Array (0 unknown, 1 filled, -1 empty), length n. clue: number[].
export function analyzeLine(vals, n, clue) {
  const auto = buildAutomaton(clue);
  for (let i = 0; i < n; i++) keyScratch[i] = vals[i] === 1 ? 49 : vals[i] === -1 ? 50 : 48;
  const key = auto.key + '|' + String.fromCharCode(...keyScratch.subarray(0, n));
  const cached = lineCache.get(key);
  if (cached) { addWork(2 + (n >> 3)); return cached; }

  const { transF, transE, accept, S, start } = auto;
  addWork(((n * S) >> 5) + n);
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
  fwdA[start] = 1;
  fcntA[start] = 1;
  let logScale = 0;
  for (let i = 0; i < n; i++) {
    const v = vals[i];
    const fb = i * S, fnb = (i + 1) * S;
    const canF = v !== -1, canE = v !== 1;
    for (let s = 0; s < S; s++) {
      if (!fwdA[fb + s]) continue;
      const c = fcntA[fb + s];
      if (canF && transF[s] >= 0) { fwdA[fnb + transF[s]] = 1; fcntA[fnb + transF[s]] += c; }
      if (canE && transE[s] >= 0) { fwdA[fnb + transE[s]] = 1; fcntA[fnb + transE[s]] += c; }
    }
    let mx = 0;
    for (let s = 0; s < S; s++) if (fcntA[fnb + s] > mx) mx = fcntA[fnb + s];
    if (mx > 0) {
      for (let s = 0; s < S; s++) fcntA[fnb + s] /= mx;
      logScale += Math.log(mx);
    }
  }
  const nb = n * S;
  for (let s = 0; s < S; s++) { bwdA[nb + s] = accept[s]; bcntA[nb + s] = accept[s]; }
  for (let i = n - 1; i >= 0; i--) {
    const v = vals[i];
    const bb = i * S, bnb = (i + 1) * S;
    const canF = v !== -1, canE = v !== 1;
    for (let s = 0; s < S; s++) {
      let ok = 0, ways = 0;
      if (canF && transF[s] >= 0 && bwdA[bnb + transF[s]]) { ok = 1; ways += bcntA[bnb + transF[s]]; }
      if (canE && transE[s] >= 0 && bwdA[bnb + transE[s]]) { ok = 1; ways += bcntA[bnb + transE[s]]; }
      bwdA[bb + s] = ok; bcntA[bb + s] = ways;
    }
    let mx = 0;
    for (let s = 0; s < S; s++) if (bcntA[bb + s] > mx) mx = bcntA[bb + s];
    if (mx > 0) for (let s = 0; s < S; s++) bcntA[bb + s] /= mx;
  }

  const contradiction = !bwdA[start];
  const prob = new Float64Array(n);
  const forced = [];
  let ambiguous = 0;
  let placementsLog = -Infinity;
  if (!contradiction) {
    let acceptWays = 0;
    for (let s = 0; s < S; s++) if (accept[s]) acceptWays += fcntA[nb + s];
    placementsLog = logScale + Math.log(Math.max(acceptWays, 1e-300));
    for (let i = 0; i < n; i++) {
      const v = vals[i];
      if (v === 1) { prob[i] = 1; continue; }
      if (v === -1) { prob[i] = 0; continue; }
      let canF = 0, canE = 0, waysF = 0, waysE = 0;
      const fb = i * S, bnb = (i + 1) * S;
      for (let s = 0; s < S; s++) {
        if (!fwdA[fb + s]) continue;
        const c = fcntA[fb + s];
        if (transF[s] >= 0 && bwdA[bnb + transF[s]]) { canF = 1; waysF += c * bcntA[bnb + transF[s]]; }
        if (transE[s] >= 0 && bwdA[bnb + transE[s]]) { canE = 1; waysE += c * bcntA[bnb + transE[s]]; }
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
  addWork(((n * S) >> 4) + n * K);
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
  addWork(((n * S) >> 5) + n * 4);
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
  addWork(((n * S) >> 4) + n);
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
  fwdA[start] = 1;
  for (let i = 0; i < n; i++) {
    const fb = i * S, fnb = (i + 1) * S;
    const wfi = wf[i], wei = we[i];
    for (let s = 0; s < S; s++) {
      const fv = fwdA[fb + s];
      if (!fv) continue;
      if (transF[s] >= 0 && wfi > 0) fwdA[fnb + transF[s]] += fv * wfi;
      if (transE[s] >= 0 && wei > 0) fwdA[fnb + transE[s]] += fv * wei;
    }
    let mx = 0;
    for (let s = 0; s < S; s++) if (fwdA[fnb + s] > mx) mx = fwdA[fnb + s];
    if (mx > 0) for (let s = 0; s < S; s++) fwdA[fnb + s] /= mx;
  }
  const nb = n * S;
  for (let s = 0; s < S; s++) bwdA[nb + s] = accept[s];
  for (let i = n - 1; i >= 0; i--) {
    const bb = i * S, bnb = (i + 1) * S;
    const wfi = wf[i], wei = we[i];
    for (let s = 0; s < S; s++) {
      let ways = 0;
      if (transF[s] >= 0) ways += wfi * bwdA[bnb + transF[s]];
      if (transE[s] >= 0) ways += wei * bwdA[bnb + transE[s]];
      bwdA[bb + s] = ways;
    }
    let mx = 0;
    for (let s = 0; s < S; s++) if (bwdA[bb + s] > mx) mx = bwdA[bb + s];
    if (mx > 0) for (let s = 0; s < S; s++) bwdA[bb + s] /= mx;
  }
  if (bwdA[start] <= 0) return null;
  const msg = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    if (vals[i] === 1) { msg[i] = 25; continue; }
    if (vals[i] === -1) { msg[i] = -25; continue; }
    let waysF = 0, waysE = 0;
    const fb = i * S, bnb = (i + 1) * S;
    for (let s = 0; s < S; s++) {
      const fv = fwdA[fb + s];
      if (!fv) continue;
      if (transF[s] >= 0) waysF += fv * bwdA[bnb + transF[s]];
      if (transE[s] >= 0) waysE += fv * bwdA[bnb + transE[s]];
    }
    if (waysF <= 0 && waysE <= 0) return null;
    if (waysE <= 0) msg[i] = 25;
    else if (waysF <= 0) msg[i] = -25;
    else msg[i] = clamp(Math.log(waysF / waysE), -25, 25);
  }
  return msg;
}

export function computeBeliefs(w, h, rowClues, colClues, grid, rounds = 160, damp = 0.7, deadlineW = Infinity, opts = {}) {
  const total = w * h;
  const Lrow = new Float64Array(total);
  const Lcol = new Float64Array(total);
  if (opts.initSeed) {
    const rng = mulberry32(opts.initSeed >>> 0);
    const amp = opts.initAmp ?? 0.6;
    for (let i = 0; i < total; i++) {
      Lrow[i] = (rng() * 2 - 1) * amp;
      Lcol[i] = (rng() * 2 - 1) * amp;
    }
  }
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
    if (workNow() > deadlineW) break;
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

export function createSolver(w, h, rowClues, colClues, seed) {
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

  const reasonLine = new Int16Array(total).fill(-1);
  const trailPos = new Int32Array(total).fill(-1);
  const solver = {
    grid,
    rng,
    _trail: trail,
    reasonLine,
    trailPos,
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
    trailLength: () => trail.length,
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
    trailPos[idx] = trail.length;
    reasonLine[idx] = -1;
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
      if (res.contradiction) { solver.lastContradictionLine = line; return false; }
      for (const [pos, val] of res.forced) {
        const idx = cellIndex(line, pos);
        if (grid[idx] === 0) {
          setCell(idx, val);
          reasonLine[idx] = line;
          const perp = line < h ? h + pos : pos;
          if (!inq[perp]) { inq[perp] = 1; queue.push(perp); }
        } else if (grid[idx] !== val) {
          solver.lastContradictionLine = line;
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
  addWork(3 + ((runs.length * clue.length) >> 3));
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

function hillClimb(g01, w, h, rowClues, colClues, seed, deadlineW) {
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
    if (workNow() > deadlineW) break;
    let improved = false;
    for (const idx of order) {
      if (total === 0) break;
      addWork(2 + ((w + h) >> 4));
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
  addWork(3 + (n >> 3));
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
// under the given seed; the work deadline is a deterministic work cap.
export function minConflicts(g01, w, h, rowClues, colClues, beliefsL, seed, deadlineW, stepBudget = Infinity) {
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
    addWork(2 + ((w + h) >> 4));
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
    if ((steps & 127) === 0 && workNow() > deadlineW) break;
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
  const t0 = workNow();
  const area = w * h;
  const nodeBudget = opts.nodeBudget ?? budgetForArea(area);
  const deadlineW = opts.deadlineW ?? t0 + 30000;
  const seed = opts.seed ?? hashSeed(w + 'x' + h + ':' + JSON.stringify(rowClues) + ':' + JSON.stringify(colClues));
  const solver = createSolver(w, h, rowClues, colClues, seed);
  const failed = new Set();
  const buf = new Int8Array(Math.max(w, h));
  let solution = null;
  let status = 'exhausted';
  const climbReserve = clamp(Math.round(area * 1.2), 700, 5000);
  let dfsDeadlineW = deadlineW - climbReserve;
  // BP cap: 45% of slice, 58% for large puzzles — glassy instances need
  // full BP convergence or the core search explodes. BP self-terminates
  // on convergence, so the higher cap only binds when it is needed.
  const bpDeadlineW = t0 + Math.round((deadlineW - t0) * (area >= 2500 ? 0.55 : 0.45));
  const warm = opts.warm ?? null;
  const stage = warm?.stage ?? 0;
  let beliefsL = warm?.beliefsL ?? null;
  let crState = warm?.crState ?? null;
  let mcBest = warm?.bestGrid01
    ? { grid01: warm.bestGrid01, violation: warm.bestViolation ?? Infinity }
    : null;
  let bpRoundsUsed = warm?.bpRoundsUsed ?? 0;
  let lastBeliefKnown = -1;
  let beliefRefreshes = 0;
  let lastRefreshNode = 0;
  let refreshEnabled = true;
  let shavingEnabled = true;
  let plainDfsW0 = 0;
  const diag = { bpWork: 0, mcWork: 0, dfsWork: 0, mc2Work: 0, mcSteps: 0 };
  // mcBest declared above (warm-start aware): best complete grid so far.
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
    addWork(6 + (area >> 7));
    if (solver.nodes > nodeBudget) { const e = new Error('node budget'); e.code = 'BUDGET'; throw e; }
    if (solver.nodes > (solver.nodeCap ?? Infinity)) { const e = new Error('node slice'); e.code = 'SLICE'; throw e; }
    if ((solver.nodes & 63) === 0 && workNow() > dfsDeadlineW) {
      const e = new Error('deadline'); e.code = 'TIMEOUT'; throw e;
    }
    if (!solver.propagate(queueInit)) return false;
    if (shavingEnabled && depth <= 2 && solver.knownCount < area && workNow() < dfsDeadlineW - 500) {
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
        if (workNow() > dfsDeadlineW - 300) break;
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
      workNow() < dfsDeadlineW - 1500
    ) {
      const bp = computeBeliefs(w, h, rowClues, colClues, solver.grid, 40, 0.7, bpDeadlineW);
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
        const bpRoundsTarget = area >= 2500 ? 170 : area >= 900 ? 120 : 90;
        if (area >= 400 && stage === 0 && workNow() < bpDeadlineW) {
          const bpW0 = workNow();
          const bp = computeBeliefs(w, h, rowClues, colClues, solver.grid, bpRoundsTarget, 0.7, bpDeadlineW);
          diag.bpWork = workNow() - bpW0;
          if (bp) { beliefsL = bp.L; bpRoundsUsed = bp.roundsUsed; lastBeliefKnown = solver.knownCount; }
        } else if (area >= 900 && stage >= 1 && beliefsL && deadlineW - t0 >= 4000 && workNow() < bpDeadlineW) {
          // Warm retry diversification: fresh alternate BP (damping 0.5,
          // per-stage seeded init) merged into the carried beliefs with a
          // veto rule — cells the alternate run strongly contradicts are
          // shrunk so threshold fixing skips them; strong agreements get
          // a small boost. Fixing sets change per retry instead of
          // repeating the failed warm path.
          const bpW0 = workNow();
          const bp2 = computeBeliefs(w, h, rowClues, colClues, solver.grid, bpRoundsTarget, 0.5, bpDeadlineW,
            { initSeed: (seed + stage * 2654435761) >>> 0, initAmp: 0.9 });
          if (bp2) {
            const out = new Float64Array(area);
            for (let i = 0; i < area; i++) {
              if (solver.grid[i] !== 0) { out[i] = beliefsL[i]; continue; }
              const a = beliefsL[i], b = bp2.L[i];
              if ((a >= 0) !== (b >= 0) && Math.abs(b) > 4) out[i] = a * 0.25;
              else if ((a >= 0) === (b >= 0) && Math.abs(b) > 6) out[i] = clamp(a * 1.15, -30, 30);
              else out[i] = a;
            }
            beliefsL = out;
            lastBeliefKnown = solver.knownCount;
          }
          diag.bpWork = workNow() - bpW0;
        } else if (beliefsL) {
          lastBeliefKnown = solver.knownCount;
        }
        // Phases for large puzzles: BP -> min-conflicts -> core-DFS threshold
        // sweep (fix BP-confident cells, probing DFS on the residual core) ->
        // LNS repair -> second sweep. Warm retries skip BP/MC-A and escalate.
        if (beliefsL && area >= 900) {
          const fillFromBeliefs = () => {
            const g = new Uint8Array(area);
            for (let i = 0; i < area; i++) {
              g[i] = solver.grid[i] === 1 ? 1 : solver.grid[i] === -1 ? 0 : beliefsL[i] >= 0 ? 1 : 0;
            }
            return g;
          };
          let bestComplete = mcBest && mcBest.grid01
            ? { grid01: mcBest.grid01, violation: mcBest.violation }
            : { grid01: fillFromBeliefs(), violation: Infinity };
          if (!Number.isFinite(bestComplete.violation)) {
            bestComplete.violation = gridViolation(bestComplete.grid01, w, h, rowClues, colClues);
          }
          mcBest = bestComplete;
          const acceptComplete = (grid01, violation) => {
            if (violation < bestComplete.violation) {
              bestComplete = { grid01, violation };
              mcBest = bestComplete;
            }
            if (bestComplete.violation === 0 && !solution) {
              const cand = new Int8Array(area);
              for (let i = 0; i < area; i++) cand[i] = bestComplete.grid01[i] ? 1 : -1;
              if (verifyGrid(cand, w, h, rowClues, colClues)) {
                solution = cand;
                status = 'solved-mc';
              }
            }
          };
          const baseCheckpoint = solver.trailLength();
          let lnsNodesUsed = 0;
          const LNS_NODE_BUDGET = 220000;
          const runLNS = (g01) => {
            refreshEnabled = false;
            const savedDfsDeadlineW = dfsDeadlineW;
            dfsDeadlineW = Math.max(dfsDeadlineW, deadlineW - 1200);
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
            const thresholds = [3, 5, 8, 12, 20, 1e9];
            for (let iter = 0; iter < thresholds.length; iter++) {
              if (lnsNodesUsed > LNS_NODE_BUDGET) break;
              if (workNow() > dfsDeadlineW - 200) break;
              let sliceNodes = 8000;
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
                const lnsW0 = workNow();
                const nodesBefore = solver.nodes;
                let threw = null;
                let ok = false;
                try { ok = dfs([...queue]); } catch (e) { threw = e; }
                lnsNodesUsed += solver.nodes - nodesBefore;
                diag.dfsWork += workNow() - lnsW0;
                if (ok) { status = 'solved-lns'; solver.nodeCap = Infinity; refreshEnabled = true; dfsDeadlineW = savedDfsDeadlineW; return true; }
                if (threw) {
                  if (threw.code === 'TIMEOUT') { dfsDeadlineW = savedDfsDeadlineW; throw threw; }
                  if (threw.code !== 'SLICE' && threw.code !== 'BUDGET') throw threw;
                  if (sliceNodes < 72000 && lnsNodesUsed <= LNS_NODE_BUDGET && workNow() < dfsDeadlineW - 200) { sliceNodes *= 3; continue; }
                }
                break;
              }
            }
            solver.undoTo(baseCheckpoint);
            solver.nodeCap = Infinity;
            refreshEnabled = true;
            dfsDeadlineW = savedDfsDeadlineW;
            return false;
          };
          const reasonCache = new Map();
          // Fine-grained conflict analysis: a forced cell's reason is a
          // deletion-minimal subset of known cells in its reason line that
          // still forces it (tested with the line DP). Walking these
          // reasons from a contradiction line yields the few externally-set
          // cells actually responsible, instead of whole lines.
          const lineClueOf = (line) => (line < h ? rowClues[line] : colClues[line - h]);
          const minimizeKnown = (line, excludePos, testFn, beforePos = Infinity) => {
            const n = solver.lineLength(line);
            const clue = lineClueOf(line);
            const K = new Set();
            for (let q = 0; q < n; q++) {
              if (q === excludePos) continue;
              const ci = solver.cellIndex(line, q);
              if (solver.grid[ci] !== 0 && solver.trailPos[ci] < beforePos) K.add(q);
            }
            const vals = new Int8Array(n);
            const buildVals = () => {
              vals.fill(0);
              for (const q of K) vals[q] = solver.grid[solver.cellIndex(line, q)];
              return vals;
            };
            // Try removing later-set cells first (keeps early causes).
            const order = [...K].sort((a, b) => solver.trailPos[solver.cellIndex(line, b)] - solver.trailPos[solver.cellIndex(line, a)]);
            for (const q of order) {
              K.delete(q);
              if (!testFn(analyzeLine(buildVals(), n, clue))) K.add(q);
            }
            return [...K].map((q) => solver.cellIndex(line, q));
          };
          const fineReason = (line, idx) => {
            const pos = line < h ? idx % w : Math.floor(idx / w);
            const n = solver.lineLength(line);
            let valsKey = '';
            for (let q = 0; q < n; q++) valsKey += solver.grid[solver.cellIndex(line, q)] + 1;
            const key = line + '|' + pos + '|' + valsKey;
            if (reasonCache.has(key)) return reasonCache.get(key);
            const val = solver.grid[idx];
            const cells = minimizeKnown(line, pos, (res) => !res.contradiction && res.forced.some(([p, v]) => p === pos && v === val), solver.trailPos[idx]);
            reasonCache.set(key, cells);
            return cells;
          };
          // Walk fine reasons backwards from a contradiction line to the
          // externally-set (fixing/decision) cells that caused it, up to a
          // depth limit. Shallow walks already capture wrong cells (they sit
          // close to contradictions) at a fraction of the cost; callers
          // escalate depth when a conflict repeats. Base cells (set before
          // baseCheckpoint) are sound leaves.
          const collectConflict = (contraLine, maxDepth = 3) => {
            const participants = new Set();
            if (contraLine < 0) return participants;
            const seen = new Set();
            const queue = [];
            // Seed with a deletion-minimal contradictory subset of the
            // contradiction line's known cells.
            for (const ci of minimizeKnown(contraLine, -1, (res) => res.contradiction)) queue.push([ci, 0]);
            let expansions = 0;
            while (queue.length) {
              const [idx, depth] = queue.pop();
              if (seen.has(idx)) continue;
              seen.add(idx);
              if (solver.grid[idx] === 0) continue;
              if (solver.trailPos[idx] < baseCheckpoint) continue;
              const reason = solver.reasonLine[idx];
              if (reason < 0) { participants.add(idx); continue; }
              if (depth >= maxDepth || expansions >= 600) continue;
              expansions++;
              for (const ci of fineReason(reason, idx)) queue.push([ci, depth + 1]);
            }
            return participants;
          };

          // --- Probing DFS on the current partial grid: probe ambiguous cells
          // (both values + propagation) to detect forced cells and branch on
          // max probe gain. Returns 'solved' | 'cap' | 'unsat'; on failure the
          // grid is restored to its entry state.
          const runProbingDfs = (cap, attemptDeadlineW) => {
            const entryCp = solver.trailLength();
            const failedCore = new Set();
            let coreNodes = 0;
            let capHit = false;
            let conflictCell = -1;
            let conflictCells = [];
            const recordConflict = (participants, cellIdx) => {
              if (conflictCell >= 0 || !participants) return;
              conflictCell = cellIdx;
              conflictCells = [...participants].filter((c) => c !== cellIdx);
            };
            const probeCell = (idx) => {
              const row = Math.floor(idx / w), col = h + (idx % w);
              const res = {};
              for (const val of [1, -1]) {
                const cp = solver.trailLength();
                const before = solver.knownCount;
                solver.setCell(idx, val);
                const ok = solver.propagate([row, col]);
                const participants = ok || conflictCell >= 0 ? null : collectConflict(solver.lastContradictionLine ?? -1);
                res[val] = { ok, gain: solver.knownCount - before, participants };
                solver.undoTo(cp);
              }
              return res;
            };
            const coreDfs = (depth) => {
              coreNodes++;
              solver.nodes++;
              addWork(10 + (area >> 6));
              if (coreNodes > cap) { capHit = true; return false; }
              if ((coreNodes & 15) === 0 && workNow() > attemptDeadlineW) { capHit = true; return false; }
              if (solver.knownCount === area) {
                if (verifyGrid(solver.grid, w, h, rowClues, colClues)) {
                  solution = Int8Array.from(solver.grid);
                  status = 'solved-core';
                  return true;
                }
                return false;
              }
              const key = solver.hash1 + '_' + solver.hash2;
              if (failedCore.has(key)) return false;
              const unknowns = [];
              for (let i = 0; i < area; i++) if (solver.grid[i] === 0) unknowns.push(i);
              unknowns.sort((a, b) => Math.abs(beliefsL[a]) - Math.abs(beliefsL[b]));
              const probeSet = unknowns.slice(0, depth < 2 ? 48 : 16);
              let bestIdx = -1, bestGain = -1;
              const forcedNow = [];
              let probeCount = 0;
              for (const idx of probeSet) {
                if (solver.grid[idx] !== 0) continue;
                if ((++probeCount & 7) === 0 && workNow() > attemptDeadlineW) { capHit = true; return false; }
                const res = probeCell(idx);
                if (!res[1].ok && !res[-1].ok) {
                  const cs = new Set();
                  for (const c of res[1].participants ?? []) cs.add(c);
                  for (const c of res[-1].participants ?? []) cs.add(c);
                  recordConflict(cs, idx);
                  if (failedCore.size < 200000) failedCore.add(key);
                  return false;
                }
                if (!res[1].ok || !res[-1].ok) { forcedNow.push([idx, res[1].ok ? 1 : -1]); continue; }
                const g = res[1].gain + res[-1].gain;
                if (g > bestGain) { bestGain = g; bestIdx = idx; }
              }
              if (forcedNow.length) {
                const cp = solver.trailLength();
                const queue = new Set();
                for (const [idx, val] of forcedNow) {
                  if (solver.grid[idx] === 0) {
                    solver.setCell(idx, val);
                    queue.add(Math.floor(idx / w));
                    queue.add(h + (idx % w));
                  }
                }
                if (!solver.propagate([...queue])) {
                  if (conflictCell < 0) recordConflict(collectConflict(solver.lastContradictionLine ?? -1), forcedNow[0][0]);
                  solver.undoTo(cp);
                  return false;
                }
                const r = coreDfs(depth);
                solver.undoTo(cp);
                if (!r && !capHit && failedCore.size < 200000) failedCore.add(key);
                return r;
              }
              if (bestIdx < 0) bestIdx = unknowns[0];
              const first = beliefsL[bestIdx] >= 0 ? 1 : -1;
              const row = Math.floor(bestIdx / w), col = h + (bestIdx % w);
              for (const val of [first, -first]) {
                const cp = solver.trailLength();
                solver.setCell(bestIdx, val);
                const ok = solver.propagate([row, col]);
                if (!ok && conflictCell < 0) recordConflict(collectConflict(solver.lastContradictionLine ?? -1), bestIdx);
                if (ok && coreDfs(depth + 1)) return true;
                solver.undoTo(cp);
                if (capHit) return false;
              }
              if (failedCore.size < 200000) failedCore.add(key);
              return false;
            };
            const w0p = workNow();
            const ok = coreDfs(0);
            diag.dfsWork += workNow() - w0p;
            diag.coreNodes = (diag.coreNodes ?? 0) + coreNodes;
            if (!ok) solver.undoTo(entryCp);
            return { result: ok ? 'solved' : capHit ? 'cap' : 'unsat', nodes: coreNodes, conflictCell, conflictCells };
          };

          // Placement-branching DFS on the current partial grid (cheaper
          // nodes than probing DFS; used as second engine on cap-hit).
          // Returns 'solved' | 'unsat' | 'cap'; grid restored on failure.
          const runPlacementDfs = (nodeCap, attemptDeadlineW) => {
            const entryCp = solver.trailLength();
            const savedDeadlineW = dfsDeadlineW;
            const savedBeliefs = beliefsL;
            dfsDeadlineW = attemptDeadlineW;
            refreshEnabled = false;
            shavingEnabled = false;
            solver.nodeCap = solver.nodes + nodeCap;
            const t0 = workNow();
            let ok = false, threw = null;
            try { ok = dfs(allLines); } catch (e) { threw = e; }
            diag.dfsWork += workNow() - t0;
            solver.nodeCap = Infinity;
            refreshEnabled = true;
            shavingEnabled = true;
            beliefsL = savedBeliefs;
            dfsDeadlineW = savedDeadlineW;
            if (ok) { status = 'solved-core'; return 'solved'; }
            solver.undoTo(entryCp);
            if (threw && threw.code !== 'SLICE' && threw.code !== 'BUDGET' && threw.code !== 'TIMEOUT') throw threw;
            return threw ? 'cap' : 'unsat';
          };

          // Confident-branching DFS: branch on the most confident unknown
          // cell (BP sign first). On clean cores this cascades through
          // propagation in a handful of nodes; on poisoned cores it proves
          // unsat almost immediately, which makes it the right engine for
          // conflict-driven repair rounds.
          const runConfDfs = (cap, attemptDeadlineW, conflictDepth = 3, branchSeed = 0) => {
            const entryCp = solver.trailLength();
            const failed = new Set();
            let nodes = 0;
            let capHit = false;
            let conflictCells = [];
            const conflictSet = new Set();
            let conflictCount = 0;
            let conflictSig = '';
            let conflictBranchCell = -1;
            let conflictBranchVal = 0;
            const dfsC = () => {
              nodes++;
              solver.nodes++;
              addWork(6 + (area >> 6));
              if (nodes > cap) { capHit = true; return false; }
              if ((nodes & 255) === 0 && workNow() > attemptDeadlineW) { capHit = true; return false; }
              if (solver.knownCount === area) {
                if (verifyGrid(solver.grid, w, h, rowClues, colClues)) {
                  solution = Int8Array.from(solver.grid);
                  status = 'solved-core';
                  return true;
                }
                return false;
              }
              const key = solver.hash1 + '_' + solver.hash2;
              if (failed.has(key)) return false;
              let best = -1, bestAbs = -1;
              for (let i = 0; i < area; i++) {
                if (solver.grid[i] !== 0) continue;
                let a = Math.abs(beliefsL[i]);
                if (branchSeed) a += ((Math.imul(i, 2654435761) + Math.imul(branchSeed, 40503)) >>> 0) % 1000 / 500;
                if (a > bestAbs) { bestAbs = a; best = i; }
              }
              const first = beliefsL[best] >= 0 ? 1 : -1;
              const row = Math.floor(best / w), col = h + (best % w);
              for (const val of [first, -first]) {
                const cp = solver.trailLength();
                solver.setCell(best, val);
                const ok = solver.propagate([row, col]);
                if (!ok && conflictCount < 40) {
                  conflictCount++;
                  if (conflictCells.length === 0) {
                    conflictSig = (solver.lastContradictionLine ?? -1) + ':' + best;
                    conflictBranchCell = best;
                    conflictBranchVal = val;
                  }
                  for (const c of collectConflict(solver.lastContradictionLine ?? -1, conflictDepth)) {
                    if (c !== best && !conflictSet.has(c)) { conflictSet.add(c); conflictCells.push(c); }
                  }
                }
                if (ok && dfsC()) return true;
                solver.undoTo(cp);
                if (capHit) return false;
              }
              if (failed.size < 200000) failed.add(key);
              return false;
            };
            const t0 = workNow();
            const ok = dfsC();
            diag.dfsWork += workNow() - t0;
            diag.coreNodes = (diag.coreNodes ?? 0) + nodes;
            if (!ok) solver.undoTo(entryCp);
            return { result: ok ? 'solved' : capHit ? 'cap' : 'unsat', nodes, conflictCells, conflictSig, conflictBranchCell, conflictBranchVal };
          };

          // --- Core conflict repair: fix BP-confident cells, prove the core
          // unsat with probing DFS (cheap when poisoned), flip the most
          // conflict-active fixing cells, repeat. Clean cores solve in a
          // handful of nodes, so rounds stay fast until the wrong cells are
          // flipped.
          const coreConflictRepair = (attemptDeadlineW) => {
            // Retry diversity: later stages vary the fixing threshold, and
            // stage 3 restarts clean (accumulated bans/flips can trap the
            // search in a local optimum).
            const freshRestart = stage === 3;
            const banned = new Set(freshRestart ? [] : (crState?.banned ?? []));
            const sThr = stage === 0 ? 8 : [12, 6, 10, 8][(stage - 1) % 4];
            const bpSign = (i) => (beliefsL[i] >= 0 ? 1 : -1);
            const fixedSet = new Set();
            solver.undoTo(baseCheckpoint);
            solver.propagate(allLines);
            // BP-variant consensus: a second BP run (different damping and
            // init) disagrees with the first mainly on its error clusters.
            // Fix only cells both variants agree on confidently.
            let l2Arr = crState?.l2 ?? null;
            if (!l2Arr) {
              const gridSnap = Int8Array.from(solver.grid);
              const r2 = computeBeliefs(w, h, rowClues, colClues, gridSnap, 100, 0.5, attemptDeadlineW, { initSeed: 12345 });
              l2Arr = [...r2.L];
            }
            for (let i = 0; i < area; i++) {
              if (solver.grid[i] !== 0 || banned.has(i)) continue;
              if (Math.abs(beliefsL[i]) < sThr) continue;
              if (stage < 2 && ((l2Arr[i] >= 0) !== (beliefsL[i] >= 0) || Math.abs(l2Arr[i]) < 4)) continue;
              fixedSet.add(i);
            }
            const decisions = new Map(freshRestart ? [] : (crState?.decisions ?? [])); // cell -> flipped value (cluster flips)
            const valOf = (i) => decisions.get(i) ?? bpSign(i);
            const fixBatch = (cells) => {
              const rec = (cs) => {
                if (!cs.length) return -1;
                const cp = solver.trailLength();
                const q = new Set();
                for (const i of cs) {
                  if (solver.grid[i] === 0) {
                    solver.setCell(i, valOf(i));
                    q.add(Math.floor(i / w));
                    q.add(h + (i % w));
                  }
                }
                if (solver.propagate([...q])) return -1;
                solver.undoTo(cp);
                if (cs.length === 1) return cs[0];
                const mid = cs.length >> 1;
                const o1 = rec(cs.slice(0, mid));
                if (o1 >= 0) return o1;
                return rec(cs.slice(mid));
              };
              return rec(cells);
            };
            // Build the fixed state for a candidate fixing set; returns a
            // cleanliness grade (higher = cleaner): conf-DFS nodes needed to
            // prove unsat (poisoned sets prove in a handful), with the
            // both-fail probe count as tiebreak.
            let gradeBuilds = 0, gradeWork = 0;
            const buildState = (S) => {
              solver.undoTo(baseCheckpoint);
              solver.propagate(allLines);
              const cells = [...S].sort((a, b) => Math.abs(beliefsL[b]) - Math.abs(beliefsL[a]));
              for (let s = 0; s < cells.length; s += 200) {
                const offender = fixBatch(cells.slice(s, s + 200));
                if (offender >= 0) { S.delete(offender); banned.add(offender); }
              }
            };
            const buildAndGrade = (S) => {
              const t0 = workNow();
              gradeBuilds++;
              buildState(S);
              const res = runConfDfs(120, attemptDeadlineW, 0);
              if (res.result === 'solved') { gradeWork += workNow() - t0; return 10000000; }
              // Both-fail probes discriminate when proof length saturates:
              // a poisoned set makes specific core cells fail both values.
              const unknowns = [];
              for (let i = 0; i < area; i++) if (solver.grid[i] === 0) unknowns.push(i);
              unknowns.sort((a, b) => Math.abs(beliefsL[a]) - Math.abs(beliefsL[b]));
              let bothFail = 0;
              for (const idx of unknowns.slice(0, 32)) {
                if (solver.grid[idx] !== 0) continue;
                const row = Math.floor(idx / w), col = h + (idx % w);
                let fails = 0;
                for (const val of [1, -1]) {
                  const cp = solver.trailLength();
                  solver.setCell(idx, val);
                  if (!solver.propagate([row, col])) fails++;
                  solver.undoTo(cp);
                }
                if (fails === 2) bothFail++;
              }
              // Grade: harder unsat proof = cleaner set (poisoned sets prove
              // in a handful of nodes; each wrong cell removed lengthens it).
              // Two-tier: when the 120-node proof saturates, re-prove with a
              // 2000-node cap so late-stage removals still register.
              let g = Math.min(res.nodes, 120) * 100 + (32 - bothFail);
              if (res.nodes >= 120) {
                const res2 = runConfDfs(2000, attemptDeadlineW, 0);
                if (res2.result === 'solved') { gradeWork += workNow() - t0; return 10000000; }
                g = 12000 + Math.min(res2.nodes, 2000);
              }
              gradeWork += workNow() - t0;
              return g;
            };
            const S = new Set(fixedSet);
            let base = buildAndGrade(S);
            if (process.env.NONO_DEBUG) console.error(`groupTest base grade=${base} S=${S.size}`);
            if (process.env.NONO_DEBUG) console.error(`groupTest builds=${gradeBuilds} gradeWork=${gradeWork}`);
            // Graded group testing: split suspect ranges; recurse only into
            // ranges whose removal raises the grade (they contain wrong
            // cells). Single cells whose removal raises the grade are banned.
            const isolate = (range) => {
              if (!range.length || workNow() > attemptDeadlineW - 100) return;
              if (range.length === 1) {
                const c = range[0];
                const S2 = new Set(S);
                S2.delete(c);
                const g = buildAndGrade(S2);
                if (g > base) {
                  S.delete(c);
                  banned.add(c);
                  base = g;
                  if (process.env.NONO_DEBUG) console.error(`groupTest ban ${c} grade=${base} S=${S.size}`);
                }
                return;
              }
              const mid = range.length >> 1;
              const left = range.slice(0, mid);
              const right = range.slice(mid);
              const S2 = new Set(S);
              for (const c of left) S2.delete(c);
              if (buildAndGrade(S2) > base) isolate(left);
              if (workNow() > attemptDeadlineW - 100) return;
              const S3 = new Set(S);
              for (const c of right) S3.delete(c);
              if (buildAndGrade(S3) > base) isolate(right);
            };
            // Late-stage polish: when the unsat proof is already long the
            // set is nearly clean and grade increments saturate. Test bans
            // and flips of proof participants directly against a solve
            // oracle (conf-DFS): a clean core solves in a few hundred nodes.
            const musPolish = (baseNodes) => {
              for (let round = 0; round < 6; round++) {
                if (workNow() > attemptDeadlineW - 100) return 'none';
                buildState(S);
                const proof = runConfDfs(20000, attemptDeadlineW, 2);
                if (proof.result === 'solved') return 'solved';
                if (proof.result !== 'unsat') return 'none';
                const parts = (proof.conflictCells ?? []).filter((c) => S.has(c) && !decisions.has(c));
                parts.sort((a, b) => Math.abs(beliefsL[a]) - Math.abs(beliefsL[b]));
                if (process.env.NONO_DEBUG) console.error(`groupTest musPolish round=${round} parts=${parts.length} nodes=${proof.nodes}`);
                let progressed = false;
                for (const c of parts.slice(0, 24)) {
                  if (workNow() > attemptDeadlineW - 100) return 'none';
                  const S2 = new Set(S);
                  S2.delete(c);
                  buildState(S2);
                  const t = runConfDfs(3000, attemptDeadlineW, 0);
                  if (t.result === 'solved') { S.delete(c); banned.add(c); return 'solved'; }
                  if (t.nodes >= 2900 || t.nodes > proof.nodes * 1.25 + 40) {
                    S.delete(c);
                    banned.add(c);
                    progressed = true;
                    if (process.env.NONO_DEBUG) console.error(`groupTest musBan ${c} nodes=${t.nodes}`);
                    break;
                  }
                }
                if (progressed) continue;
                // Pair flips among participants (distance ≤ 2).
                const pset = new Set(parts);
                let flipped = false;
                outerPair: for (const c of parts.slice(0, 24)) {
                  const x = c % w, y = Math.floor(c / w);
                  const nbrs = [];
                  if (x + 1 < w) nbrs.push(c + 1);
                  if (y + 1 < h) nbrs.push(c + w);
                  if (x + 2 < w) nbrs.push(c + 2);
                  if (y + 2 < h) nbrs.push(c + 2 * w);
                  for (const n of nbrs) {
                    if (!pset.has(n) || decisions.has(n)) continue;
                    if (workNow() > attemptDeadlineW - 100) return 'none';
                    decisions.set(c, -bpSign(c));
                    decisions.set(n, -bpSign(n));
                    buildState(S);
                    const t = runConfDfs(3000, attemptDeadlineW, 0);
                    if (t.result === 'solved') return 'solved';
                    if (t.nodes >= 2900 || t.nodes > proof.nodes * 1.25 + 40) {
                      flipped = true;
                      if (process.env.NONO_DEBUG) console.error(`groupTest musFlip ${c},${n} nodes=${t.nodes}`);
                      break outerPair;
                    }
                    decisions.delete(c);
                    decisions.delete(n);
                  }
                }
                if (!flipped) break;
              }
              // Phase 2: probing DFS on the fixed core; on unsat, bulk-unfix
              // the first conflict's participants (lowest |L| first).
              let anyProgress = false;
              for (let iter = 0; iter < 8; iter++) {
                if (workNow() > attemptDeadlineW - 100) break;
                buildState(S);
                const pr = runProbingDfs(20000, attemptDeadlineW);
                if (pr.result === 'solved') return 'solved';
                if (pr.result !== 'unsat') break;
                const cand = (pr.conflictCells ?? []).filter((c) => S.has(c) && !decisions.has(c));
                cand.sort((a, b) => Math.abs(beliefsL[a]) - Math.abs(beliefsL[b]));
                const unfix = cand.slice(0, 40);
                if (process.env.NONO_DEBUG) console.error(`groupTest musProbe iter=${iter} nodes=${pr.nodes} unfix=${unfix.length}`);
                if (!unfix.length) break;
                for (const c of unfix) { S.delete(c); banned.add(c); }
                anyProgress = true;
              }
              return anyProgress ? 'progress' : 'none';
            };
            let lastPlateauSig = '';
            let fullIsolateDone = false;
            for (let outer = 0; outer < 12; outer++) {
              if (workNow() > attemptDeadlineW - 100) break;
              const bannedBefore = banned.size;
              const baseBefore = base;
              if (outer === 0 && (stage === 0 || freshRestart) && base < 10000000) isolate([...S]);
              buildAndGrade(S);
              if (solver.knownCount === area) {
                if (verifyGrid(solver.grid, w, h, rowClues, colClues)) {
                  solution = Int8Array.from(solver.grid);
                  status = 'solved-conflict-repair';
                  crState = { banned: [...banned], decisions: [...decisions], suspect: [...(crState?.suspect ?? new Float64Array(area))], l2: l2Arr };
                  return true;
                }
                break;
              }
              const res = runConfDfs(20000, attemptDeadlineW, 0);
              if (process.env.NONO_DEBUG) console.error(`groupTest outer=${outer} grade=${base} S=${S.size} banned=${banned.size} core=${area - solver.knownCount} result=${res.result} nodes=${res.nodes} builds=${gradeBuilds} gradeWork=${gradeWork}`);
              if (res.result === 'solved') {
                status = 'solved-conflict-repair';
                crState = { banned: [...banned], decisions: [...decisions], suspect: [...(crState?.suspect ?? new Float64Array(area))], l2: l2Arr };
                return true;
              }
              if (res.result === 'cap') {
                const pr = runProbingDfs(6000, attemptDeadlineW);
                if (pr.result === 'solved') {
                  status = 'solved-conflict-repair';
                  crState = { banned: [...banned], decisions: [...decisions], suspect: [...(crState?.suspect ?? new Float64Array(area))], l2: l2Arr };
                  return true;
                }
                break;
              }
              // Group-test the union of participants from every conflict in
              // the unsat proof: collectively they implicate the remaining
              // wrong cells even when single removals do not raise the grade.
              const parts = (res.conflictCells ?? []).filter((c) => S.has(c));
              if (process.env.NONO_DEBUG) console.error(`groupTest plateau parts=${parts.length} sig=${res.conflictSig}`);
              if (!parts.length) break;
              if (res.nodes >= 120) {
                const mp = musPolish(res.nodes);
                if (mp === 'solved') {
                  status = 'solved-conflict-repair';
                  crState = { banned: [...banned], decisions: [...decisions], suspect: [...(crState?.suspect ?? new Float64Array(area))], l2: l2Arr };
                  return true;
                }
                if (mp === 'progress') { base = buildAndGrade(S); continue; }
              }
              if (res.conflictSig !== lastPlateauSig) isolate(parts);
              lastPlateauSig = res.conflictSig;
              base = buildAndGrade(S);
              if (banned.size === bannedBefore && base === baseBefore) {
                // Swap-cluster scan: adjacent fixed pairs whose joint flip
                // is line-consistent while each single flip contradicts.
                // Wrong BP cells cluster as local swaps; flipping a true
                // cluster makes the unsat proof harder or solves outright.
                const lineValsOf = (line) => {
                  const n = solver.lineLength(line);
                  const vals = new Int8Array(n);
                  for (let q = 0; q < n; q++) vals[q] = solver.grid[solver.cellIndex(line, q)];
                  return vals;
                };
                const flipLineOk = (line, flips) => {
                  const len = solver.lineLength(line);
                  const vals = new Int8Array(len);
                  for (let q = 0; q < len; q++) {
                    const idx = solver.cellIndex(line, q);
                    vals[q] = S.has(idx) ? valOf(idx) : 0;
                  }
                  for (const c of flips) {
                    const inLine = line < h ? Math.floor(c / w) === line : (c % w) === line - h;
                    if (!inLine) continue;
                    const pos = line < h ? c % w : Math.floor(c / w);
                    vals[pos] = -vals[pos];
                  }
                  return !analyzeLine(vals, solver.lineLength(line), line < h ? rowClues[line] : colClues[line - h]).contradiction;
                };
                const candidates = [];
                for (const c of S) {
                  if (decisions.has(c)) continue;
                  const x = c % w, y = Math.floor(c / w);
                  const nbrs = [];
                  if (x + 1 < w) nbrs.push(c + 1);
                  if (y + 1 < h) nbrs.push(c + w);
                  if (x + 2 < w) nbrs.push(c + 2);
                  if (y + 2 < h) nbrs.push(c + 2 * w);
                  for (const n of nbrs) {
                    if (!S.has(n) || decisions.has(n)) continue;
                    const lines = [...new Set([y, h + x, Math.floor(n / w), h + (n % w)])];
                    if (!lines.every((L) => flipLineOk(L, [c, n]))) continue;
                    candidates.push([c, n]);
                  }
                }
                // Local-propagation filter: flip the pair on a grid copy and
                // propagate forced cells through affected lines only. True
                // swap clusters stay consistent; innocent pairs contradict.
                const localPropOk = (cells) => {
                  // Test against S fixings only: the propagated grid's forced
                  // cells were derived from the (possibly wrong) fixings and
                  // would poison every true cluster flip.
                  const g = new Int8Array(area);
                  for (const i of S) g[i] = valOf(i);
                  for (const c of cells) g[c] = -g[c];
                  const inq = new Set();
                  const queue = [];
                  const push = (L, d) => { if (!inq.has(L)) { inq.add(L); queue.push([L, d]); } };
                  for (const c of cells) { push(Math.floor(c / w), 0); push(h + (c % w), 0); }
                  while (queue.length) {
                    const [line, d] = queue.pop();
                    inq.delete(line);
                    const len = solver.lineLength(line);
                    const vals = new Int8Array(len);
                    for (let q = 0; q < len; q++) vals[q] = g[solver.cellIndex(line, q)];
                    const res = analyzeLine(vals, len, line < h ? rowClues[line] : colClues[line - h]);
                    if (res.contradiction) return false;
                    for (const [pos, val] of res.forced) {
                      const idx = solver.cellIndex(line, pos);
                      if (g[idx] === 0) {
                        g[idx] = val;
                        if (d < 1) push(line < h ? h + pos : pos, d + 1);
                      } else if (g[idx] !== val) return false;
                    }
                  }
                  return true;
                };
                const filtered = candidates.filter((p) => localPropOk(p));
                // Triples: candidate pairs sharing a cell, line-consistent as a
                // triple. Bigger swap clusters (3 cells) fail every pair flip.
                const pairAdj = new Map();
                for (const [c, n] of candidates) {
                  if (!pairAdj.has(c)) pairAdj.set(c, []);
                  if (!pairAdj.has(n)) pairAdj.set(n, []);
                  pairAdj.get(c).push(n);
                  pairAdj.get(n).push(c);
                }
                const tripleSeen = new Set();
                const triples = [];
                for (const [c, n] of candidates) {
                  for (const m of pairAdj.get(n) ?? []) {
                    if (m === c || decisions.has(m)) continue;
                    const trip = [c, n, m].sort((a, b) => a - b);
                    const key = trip.join(',');
                    if (tripleSeen.has(key)) continue;
                    tripleSeen.add(key);
                    const lines = [...new Set(trip.flatMap((i) => [Math.floor(i / w), h + (i % w)]))];
                    if (lines.every((L) => flipLineOk(L, trip))) triples.push(trip);
                  }
                }
                const filteredTriples = triples.filter((t) => localPropOk(t));
                const units = [...filtered, ...filteredTriples];
                units.sort((a, b) => a.reduce((s, i) => s + Math.abs(beliefsL[i]), 0) - b.reduce((s, i) => s + Math.abs(beliefsL[i]), 0));
                if (process.env.NONO_DEBUG) console.error(`groupTest pairScan candidates=${candidates.length} filtered=${filtered.length} triples=${triples.length}/${filteredTriples.length}`);
                let accepted = false;
                let accepts = 0;
                for (const unit of units.slice(0, 16)) {
                  if (workNow() > attemptDeadlineW - 100 || accepts >= 3) break;
                  if (unit.some((i) => decisions.has(i))) continue;
                  for (const i of unit) decisions.set(i, -bpSign(i));
                  const g2 = buildAndGrade(S);
                  if (g2 >= 10000000) {
                    status = 'solved-conflict-repair';
                    crState = { banned: [...banned], decisions: [...decisions], suspect: [...(crState?.suspect ?? new Float64Array(area))], l2: l2Arr };
                    return true;
                  }
                  const fr = runConfDfs(1200, attemptDeadlineW, 0);
                  if (fr.result === 'solved') {
                    status = 'solved-conflict-repair';
                    crState = { banned: [...banned], decisions: [...decisions], suspect: [...(crState?.suspect ?? new Float64Array(area))], l2: l2Arr };
                    return true;
                  }
                  if (fr.nodes >= 1150 || g2 > base || fr.nodes > res.nodes * 1.5 + 15) {
                    accepted = true;
                    accepts++;
                    base = g2;
                    if (process.env.NONO_DEBUG) console.error(`groupTest pairFlip accept ${unit.join(',')} grade=${g2} nodes=${fr.nodes}`);
                    continue;
                  }
                  for (const i of unit) decisions.delete(i);
                }
                base = buildAndGrade(S);
                if (!accepted && base === baseBefore) {
                  // Stall: one full-S isolate pass (catches wrong cells
                  // outside the conflict participants) before giving up.
                  if (!fullIsolateDone) {
                    fullIsolateDone = true;
                    const bb = banned.size;
                    isolate([...S]);
                    base = buildAndGrade(S);
                    if (banned.size === bb && base === baseBefore) break;
                  } else break;
                }
              }
            }
            crState = { banned: [...banned], decisions: [...decisions], suspect: [...(crState?.suspect ?? new Float64Array(area))], l2: l2Arr };
            return false;
          };

          // --- Core DFS: fix BP-confident cells to their BP sign, then solve
          // the residual unknown core with probing-enhanced DFS. A wrong
          // fixing makes the core unsatisfiable, which is expensive to prove,
          // so attempts use modest node caps across a threshold sweep.
          const coreAttempt = (thr, cap, seedOff, fixMode, attemptDeadlineW, dfsCap = 0) => {
            solver.undoTo(baseCheckpoint);
            solver.propagate(allLines);
            const order = [];
            for (let i = 0; i < area; i++) {
              if (solver.grid[i] !== 0) continue;
              if (Math.abs(beliefsL[i]) < thr) continue;
              if (fixMode === 'agree' && (bestComplete.grid01[i] === 1) !== (beliefsL[i] >= 0)) continue;
              order.push(i);
            }
            order.sort((a, b) => Math.abs(beliefsL[b]) - Math.abs(beliefsL[a]));
            // Fix cells in batches; on contradiction bisect the batch to
            // isolate the offending cell(s), which stay unknown (suspect)
            // instead of abandoning the whole threshold.
            const fixBatch = (cells) => {
              if (!cells.length) return;
              const cp = solver.trailLength();
              const q = new Set();
              for (const i of cells) {
                if (solver.grid[i] === 0) {
                  solver.setCell(i, beliefsL[i] >= 0 ? 1 : -1);
                  q.add(Math.floor(i / w));
                  q.add(h + (i % w));
                }
              }
              if (solver.propagate([...q])) return;
              solver.undoTo(cp);
              if (cells.length === 1) return;
              const mid = cells.length >> 1;
              fixBatch(cells.slice(0, mid));
              fixBatch(cells.slice(mid));
            };
            for (let s = 0; s < order.length; s += 200) fixBatch(order.slice(s, s + 200));
            if (solver.knownCount === area) {
              if (verifyGrid(solver.grid, w, h, rowClues, colClues)) {
                solution = Int8Array.from(solver.grid);
                status = 'solved-core';
                return 'solved';
              }
              return 'contra';
            }
            const probeRes = runProbingDfs(cap, attemptDeadlineW);
            let ok = probeRes.result === 'solved';
            let capHit = probeRes.result === 'cap';
            if (process.env.NONO_DEBUG) console.error(`coreAttempt thr=${thr} mode=${fixMode} probe result=${probeRes.result} nodes=${probeRes.nodes} known=${solver.knownCount}`);
            if (ok) return 'solved';
            if (capHit && dfsCap > 0 && workNow() < attemptDeadlineW - 100) {
              // Second engine on the same fixed core: placement-branching DFS
              // (much cheaper nodes than probing DFS).
              solver.undoTo(baseCheckpoint);
              solver.propagate(allLines);
              for (let s = 0; s < order.length; s += 200) fixBatch(order.slice(s, s + 200));
              {
                const savedDeadlineW = dfsDeadlineW;
                const savedBeliefs = beliefsL;
                dfsDeadlineW = attemptDeadlineW;
                refreshEnabled = false;
                shavingEnabled = false;
                solver.nodeCap = solver.nodes + dfsCap;
                const dfsW0 = workNow();
                let threw = null;
                try { ok = dfs(allLines); } catch (e) { threw = e; }
                diag.dfsWork += workNow() - dfsW0;
                solver.nodeCap = Infinity;
                refreshEnabled = true;
                shavingEnabled = true;
                beliefsL = savedBeliefs;
                dfsDeadlineW = savedDeadlineW;
                if (ok) { status = 'solved-core'; return 'solved'; }
                if (threw && threw.code !== 'SLICE' && threw.code !== 'BUDGET' && threw.code !== 'TIMEOUT') throw threw;
                capHit = true;
              }
            }
            solver.undoTo(baseCheckpoint);
            solver.propagate(allLines);
            return capHit ? 'cap' : probeRes.nodes <= 2 ? 'unsat-fast' : 'unsat';
          };

          // --- Line repair: replace a violated line's cells with a sampled
          // placement that most reduces perpendicular violations.
          const lineRepairPass = (g01in, seedOff) => {
            const g = Uint8Array.from(g01in);
            const rng = mulberry32((seed ^ seedOff) >>> 0);
            const buf3 = new Uint8Array(Math.max(w, h));
            const rowViol = new Float64Array(h);
            const colViol = new Float64Array(w);
            const computeAll = () => {
              let total = 0;
              for (let y = 0; y < h; y++) {
                for (let x = 0; x < w; x++) buf3[x] = g[y * w + x];
                rowViol[y] = lineViolationFast(buf3, w, rowClues[y]);
                total += rowViol[y];
              }
              for (let x = 0; x < w; x++) {
                for (let y = 0; y < h; y++) buf3[y] = g[y * w + x];
                colViol[x] = lineViolationFast(buf3, h, colClues[x]);
                total += colViol[x];
              }
              return total;
            };
            let total = computeAll();
            const zeroVals = new Int8Array(Math.max(w, h));
            for (let iter = 0; iter < 60 && total > 0; iter++) {
              if (workNow() > deadlineW - 400) break;
              let line = -1, lv = 0;
              for (let y = 0; y < h; y++) if (rowViol[y] > lv) { lv = rowViol[y]; line = y; }
              for (let x = 0; x < w; x++) if (colViol[x] > lv) { lv = colViol[x]; line = h + x; }
              if (line < 0) break;
              const n = line < h ? w : h;
              const clue = line < h ? rowClues[line] : colClues[line - h];
              const beliefsLine = new Float64Array(n);
              for (let pos = 0; pos < n; pos++) {
                const idx = line < h ? line * w + pos : pos * w + (line - h);
                beliefsLine[pos] = beliefsL[idx] + (g[idx] ? 1.5 : -1.5);
              }
              const sampled = samplePlacements(zeroVals, n, clue, beliefsLine, rng, 48);
              let bestP = null, bestDelta = 0;
              const saved = new Uint8Array(n);
              for (let pos = 0; pos < n; pos++) saved[pos] = g[line < h ? line * w + pos : pos * w + (line - h)];
              for (const p of sampled) {
                for (let pos = 0; pos < n; pos++) {
                  const idx = line < h ? line * w + pos : pos * w + (line - h);
                  g[idx] = p[pos] === 1 ? 1 : 0;
                }
                let delta = -lv;
                if (line < h) {
                  for (let x = 0; x < w; x++) {
                    for (let y = 0; y < h; y++) buf3[y] = g[y * w + x];
                    delta += lineViolationFast(buf3, h, colClues[x]) - colViol[x];
                  }
                } else {
                  for (let y = 0; y < h; y++) {
                    for (let x = 0; x < w; x++) buf3[x] = g[y * w + x];
                    delta += lineViolationFast(buf3, w, rowClues[y]) - rowViol[y];
                  }
                }
                if (delta < bestDelta) { bestDelta = delta; bestP = p; }
              }
              for (let pos = 0; pos < n; pos++) {
                const idx = line < h ? line * w + pos : pos * w + (line - h);
                g[idx] = bestP ? (bestP[pos] === 1 ? 1 : 0) : saved[pos];
              }
              if (!bestP) break;
              total = computeAll();
            }
            return { grid01: g, violation: total };
          };

          // --- Region repair: contested cells (BP/MC disagreement, low
          // belief, violated-line cells) dilated by a margin stay free;
          // everything else is fixed to the BP sign and the region is
          // exact-searched. Wrong BP clusters are local, so a modest margin
          // captures them; widen the margin when the region proves unsat.
          const regionRepair = (attemptDeadlineW) => {
            const g01 = bestComplete.grid01;
            const bufR = new Uint8Array(Math.max(w, h));
            const vRows = new Uint8Array(h), vCols = new Uint8Array(w);
            for (let y = 0; y < h; y++) {
              for (let x = 0; x < w; x++) bufR[x] = g01[y * w + x];
              if (lineViolationFast(bufR, w, rowClues[y]) > 0) vRows[y] = 1;
            }
            for (let x = 0; x < w; x++) {
              for (let y = 0; y < h; y++) bufR[y] = g01[y * w + x];
              if (lineViolationFast(bufR, h, colClues[x]) > 0) vCols[x] = 1;
            }
            const contested = new Uint8Array(area);
            for (let i = 0; i < area; i++) {
              const y = Math.floor(i / w), x = i % w;
              if (Math.abs(beliefsL[i]) < 5) contested[i] = 1;
              else if ((g01[i] === 1) !== (beliefsL[i] >= 0)) contested[i] = 1;
              else if ((vRows[y] || vCols[x]) && Math.abs(beliefsL[i]) < 12) contested[i] = 1;
            }
            for (const margin of [1, 2, 3, 5, 8]) {
             for (let iter = 0; iter < 12; iter++) {
              if (workNow() > attemptDeadlineW - 100) return false;
              const region = new Uint8Array(area);
              for (let i = 0; i < area; i++) {
                if (!contested[i]) continue;
                const y = Math.floor(i / w), x = i % w;
                for (let dy = -margin; dy <= margin; dy++) {
                  const yy = y + dy;
                  if (yy < 0 || yy >= h) continue;
                  for (let dx = -margin; dx <= margin; dx++) {
                    const xx = x + dx;
                    if (xx < 0 || xx >= w) continue;
                    region[yy * w + xx] = 1;
                  }
                }
              }
              let regionSize = 0;
              for (let i = 0; i < area; i++) regionSize += region[i];
              if (process.env.NONO_DEBUG) console.error(`region margin=${margin} size=${regionSize}`);
              if (regionSize > 2200) return false;
              solver.undoTo(baseCheckpoint);
              solver.propagate(allLines);
              const cells = [];
              for (let i = 0; i < area; i++) if (!region[i] && solver.grid[i] === 0) cells.push(i);
              cells.sort((a, b) => Math.abs(beliefsL[b]) - Math.abs(beliefsL[a]));
              const fixBatch = (cs) => {
                if (!cs.length) return;
                const cp = solver.trailLength();
                const q = new Set();
                for (const i of cs) {
                  if (solver.grid[i] === 0) {
                    solver.setCell(i, beliefsL[i] >= 0 ? 1 : -1);
                    q.add(Math.floor(i / w));
                    q.add(h + (i % w));
                  }
                }
                if (solver.propagate([...q])) return;
                solver.undoTo(cp);
                if (cs.length === 1) return;
                const mid = cs.length >> 1;
                fixBatch(cs.slice(0, mid));
                fixBatch(cs.slice(mid));
              };
              for (let s = 0; s < cells.length; s += 200) fixBatch(cells.slice(s, s + 200));
              if (solver.knownCount === area) {
                if (verifyGrid(solver.grid, w, h, rowClues, colClues)) {
                  solution = Int8Array.from(solver.grid);
                  status = 'solved-region';
                  return true;
                }
                continue;
              }
              const res = runProbingDfs(6000, attemptDeadlineW);
              if (process.env.NONO_DEBUG) console.error(`region margin=${margin} iter=${iter} size=${regionSize} core=${area - solver.knownCount} result=${res.result} nodes=${res.nodes} conflict=${res.conflictCells?.length ?? 0}`);
              if (res.result === 'solved') { status = 'solved-region'; return true; }
              if (res.result === 'cap') {
                const pr = runPlacementDfs(30000, attemptDeadlineW);
                if (process.env.NONO_DEBUG) console.error(`region margin=${margin} iter=${iter} placement=${pr}`);
                if (pr === 'solved') { status = 'solved-region'; return true; }
                if (pr === 'cap') return false;
                break; // proven unsat: widen margin
              }
              // Unsat: pull the conflict culprits into the contested set and
              // retry at the same margin; widen only when no culprits named.
              let added = 0;
              for (const c of res.conflictCells ?? []) {
                if (!contested[c]) { contested[c] = 1; added++; }
              }
              if (!added) break;
             }
            }
            return false;
          };

          // --- Exact repair around the best complete grid: fix cells where
          // the MC grid and BP agree confidently outside violated lines, run
          // probing DFS on the residual core; on a proven-unsat core, unfix
          // the least-confident fixed cells in core lines and retry. This
          // escapes confidently-wrong BP/MC clusters that poison fixed cores.
          const repairAttempt = (attemptDeadlineW) => {
            const g01 = bestComplete.grid01;
            const bufR = new Uint8Array(Math.max(w, h));
            const vRows = new Uint8Array(h), vCols = new Uint8Array(w);
            for (let y = 0; y < h; y++) {
              for (let x = 0; x < w; x++) bufR[x] = g01[y * w + x];
              if (lineViolationFast(bufR, w, rowClues[y]) > 0) vRows[y] = 1;
            }
            for (let x = 0; x < w; x++) {
              for (let y = 0; y < h; y++) bufR[y] = g01[y * w + x];
              if (lineViolationFast(bufR, h, colClues[x]) > 0) vCols[x] = 1;
            }
            solver.undoTo(baseCheckpoint);
            solver.propagate(allLines);
            const fixedSet = new Set();
            for (let i = 0; i < area; i++) {
              if (solver.grid[i] !== 0) continue;
              const y = Math.floor(i / w), x = i % w;
              if (vRows[y] || vCols[x]) continue;
              if ((g01[i] === 1) !== (beliefsL[i] >= 0)) continue;
              if (Math.abs(beliefsL[i]) < 8) continue;
              fixedSet.add(i);
            }
            const fixFromSet = () => {
              const cells = [...fixedSet].sort((a, b) => Math.abs(beliefsL[b]) - Math.abs(beliefsL[a]));
              const fixBatch = (cs) => {
                if (!cs.length) return;
                const cp = solver.trailLength();
                const q = new Set();
                for (const i of cs) {
                  if (solver.grid[i] === 0) {
                    solver.setCell(i, g01[i] ? 1 : -1);
                    q.add(Math.floor(i / w));
                    q.add(h + (i % w));
                  }
                }
                if (solver.propagate([...q])) return;
                solver.undoTo(cp);
                if (cs.length === 1) { fixedSet.delete(cs[0]); return; }
                const mid = cs.length >> 1;
                fixBatch(cs.slice(0, mid));
                fixBatch(cs.slice(mid));
              };
              for (let s = 0; s < cells.length; s += 200) fixBatch(cells.slice(s, s + 200));
            };
            for (let expand = 0; expand < 40; expand++) {
              if (workNow() > attemptDeadlineW - 100) break;
              solver.undoTo(baseCheckpoint);
              solver.propagate(allLines);
              fixFromSet();
              if (solver.knownCount === area) {
                if (verifyGrid(solver.grid, w, h, rowClues, colClues)) {
                  solution = Int8Array.from(solver.grid);
                  status = 'solved-repair';
                  return true;
                }
                break;
              }
              const res = runProbingDfs(3000, attemptDeadlineW);
              if (process.env.NONO_DEBUG) console.error(`repair expand=${expand} fixed=${fixedSet.size} core=${area - solver.knownCount} result=${res.result} nodes=${res.nodes} conflict=${res.conflictCell}`);
              if (res.result === 'solved') return true;
              if (res.result === 'cap') {
                // Core too hard for probing at this cap: try the cheaper
                // placement DFS, then a bigger probing cap, before giving up.
                const pr = runPlacementDfs(30000, attemptDeadlineW);
                if (process.env.NONO_DEBUG) console.error(`repair expand=${expand} placement=${pr}`);
                if (pr === 'solved') return true;
                if (pr === 'cap') {
                  const res2 = runProbingDfs(15000, attemptDeadlineW);
                  if (res2.result === 'solved') return true;
                  if (res2.result === 'cap') break;
                  res.conflictCell = res2.conflictCell;
                  res.conflictCells = res2.conflictCells;
                }
                // pr === 'unsat': fall through to conflict expansion using
                // the probing conflict recorded before the cap.
              }
              if (res.conflictCell >= 0 && res.conflictCells?.length) {
                // Conflict-directed expansion: unfix exactly the fixing cells
                // that reason-walking identified as conflict participants.
                let removed = 0;
                for (const i of res.conflictCells) {
                  if (fixedSet.delete(i)) removed++;
                }
                if (!removed) break;
                continue;
              }
              const coreLines = new Set();
              for (let i = 0; i < area; i++) {
                if (solver.grid[i] === 0) { coreLines.add(Math.floor(i / w)); coreLines.add(h + (i % w)); }
              }
              const cand = [...fixedSet].filter((i) => coreLines.has(Math.floor(i / w)) || coreLines.has(h + (i % w)));
              cand.sort((a, b) => Math.abs(beliefsL[a]) - Math.abs(beliefsL[b]));
              if (!cand.length) break;
              for (const i of cand.slice(0, 30)) fixedSet.delete(i);
            }
            solver.undoTo(baseCheckpoint);
            solver.propagate(allLines);
            return false;
          };

          const runMc = (steps, seedOff, mcDeadlineW) => {
            const mcW0 = workNow();
            const mc = minConflicts(
              bestComplete.grid01, w, h, rowClues, colClues, beliefsL,
              (seed + seedOff) >>> 0, mcDeadlineW, steps,
            );
            diag.mcWork += workNow() - mcW0;
            diag.mcSteps += mc.steps;
            acceptComplete(mc.grid01, mc.violation);
            return mc;
          };

          // Phases are step/node/work-budgeted (deterministic); the work
          // deadline is the emergency stop near the slice budget.
          const coreDeadlineW = deadlineW - 400;

          // Phase core sweep 1 (BP fixing only; needs no MC grid, and often
          // solves glassy instances in a handful of nodes).
          if (!solution && workNow() < coreDeadlineW - 200) {
            const cap1 = stage === 0 ? 1400 : 2500;
            const dfsCap1 = stage === 0 ? 4500 : 12000;
            const thrs1 = [5, 4, 6, 3, 8, 12, 2];
            let triedHigh = false;
            for (let ti = 0; ti < thrs1.length; ti++) {
              if (workNow() > coreDeadlineW - 150) break;
              if (thrs1[ti] >= 12) triedHigh = true;
              const attDl = Math.min(coreDeadlineW, workNow() + Math.max(2500, ((coreDeadlineW - workNow()) / (thrs1.length - ti)) * 2.6));
              const r = coreAttempt(thrs1[ti], cap1, 101 + thrs1[ti] * 17 + stage * 1009, 'bp', attDl, dfsCap1);
              if (r === 'solved') break;
              if (r === 'unsat-fast') {
                // BP fixing is poisoned: lower thresholds fix supersets and
                // will fail the same way. Give the highest threshold one
                // chance (wrong cells may sit below it), then stop.
                if (triedHigh) break;
                const r2 = coreAttempt(12, cap1, 101 + 12 * 17 + stage * 1009, 'bp', attDl, dfsCap1);
                if (r2 === 'solved') break;
                break;
              }
            }
          }
          // Phase core conflict repair (MUS-minimized unfixing on cheap
          // unsat proofs).
          if (!solution && workNow() < coreDeadlineW - 200) {
            const crDeadlineW = Math.min(coreDeadlineW, workNow() + (coreDeadlineW - workNow()) * 0.75);
            coreConflictRepair(crDeadlineW);
          }
          // Phase MC-A: strong local search from the BP fill (skipped on warm
          // retries, which already carry a good complete grid).
          if (!solution && stage === 0 && workNow() < coreDeadlineW - 200) {
            runMc(clamp(Math.round(area * 2.2), 5000, 12000), 0, coreDeadlineW);
          }
          // Phase MC-B + line repair.
          if (!solution && workNow() < coreDeadlineW - 200) {
            runMc(clamp(Math.round(area * 2), 4000, 10000), 7919 + stage * 104729, coreDeadlineW);
            if (!solution && bestComplete.violation <= 40) {
              const rep = lineRepairPass(bestComplete.grid01, 555 + stage * 31);
              acceptComplete(rep.grid01, rep.violation);
            }
          }
          // Phase MC-C (retries only): perturbed restarts. Flip low-margin
          // cells in violated lines of the best grid, then short MC runs
          // from the perturbed basin instead of re-walking the same one.
          if (!solution && stage >= 1 && bestComplete.violation > 20 && workNow() < coreDeadlineW - 200) {
            const rngP = mulberry32((seed ^ 0x51f15e) >>> 0);
            const buf3 = new Uint8Array(Math.max(w, h));
            for (let r = 0; r < 2 && !solution && workNow() < coreDeadlineW - 200; r++) {
              const g = Uint8Array.from(bestComplete.grid01);
              const vR = new Uint8Array(h), vC = new Uint8Array(w);
              for (let y = 0; y < h; y++) {
                for (let x = 0; x < w; x++) buf3[x] = g[y * w + x];
                if (lineViolationFast(buf3, w, rowClues[y]) > 0) vR[y] = 1;
              }
              for (let x = 0; x < w; x++) {
                for (let y = 0; y < h; y++) buf3[y] = g[y * w + x];
                if (lineViolationFast(buf3, h, colClues[x]) > 0) vC[x] = 1;
              }
              for (let i = 0; i < area; i++) {
                if (solver.grid[i] !== 0) continue;
                const x = i % w, y = Math.floor(i / w);
                if ((vR[y] || vC[x]) && Math.abs(beliefsL[i]) < 3 && rngP() < 0.5) g[i] ^= 1;
              }
              const mcW0 = workNow();
              const mc = minConflicts(g, w, h, rowClues, colClues, beliefsL,
                (seed + 31337 * (r + 1) + stage * 7919) >>> 0, coreDeadlineW,
                clamp(Math.round(area * 1.2), 3000, 8000));
              diag.mcWork += workNow() - mcW0;
              diag.mcSteps += mc.steps;
              acceptComplete(mc.grid01, mc.violation);
            }
          }
          // Phase exact repair (conflict-driven core expansion).
          if (!solution && bestComplete.violation <= 80 && workNow() < coreDeadlineW - 200) {
            repairAttempt(coreDeadlineW);
          }
          // Phase region repair (contested-cluster exact search).
          if (!solution && bestComplete.violation <= 80 && workNow() < coreDeadlineW - 200) {
            regionRepair(coreDeadlineW);
          }
          // Phase LNS exact repair around the best complete grid.
          if (!solution && bestComplete.violation <= 80 && workNow() < deadlineW - 1500) {
            runLNS(bestComplete.grid01);
            if (!solution && solver.bestGrid) {
              const cand01 = new Uint8Array(area);
              for (let i = 0; i < area; i++) {
                cand01[i] = solver.bestGrid[i] === 1 ? 1 : solver.bestGrid[i] === -1 ? 0 : beliefsL[i] >= 0 ? 1 : 0;
              }
              acceptComplete(cand01, gridViolation(cand01, w, h, rowClues, colClues));
            }
          }
          // Phase core sweep 2: bigger caps + BP∩MC agreement fixing.
          if (!solution && workNow() < coreDeadlineW - 200) {
            const cap2 = stage === 0 ? 2500 : 6000;
            const dfsCap2 = stage === 0 ? 15000 : 50000;
            const thrs2 = [5, 4, 3, 6, 2, 8, 12];
            let triedHigh2 = false;
            for (let ti = 0; ti < thrs2.length; ti++) {
              if (workNow() > coreDeadlineW - 150) break;
              if (thrs2[ti] >= 12) triedHigh2 = true;
              const attDl = Math.min(coreDeadlineW, workNow() + Math.max(2500, ((coreDeadlineW - workNow()) / (thrs2.length - ti)) * 2.6));
              const r = coreAttempt(thrs2[ti], cap2, 7331 + thrs2[ti] * 29 + stage * 7919, 'agree', attDl, dfsCap2);
              if (r === 'solved') break;
              if (r === 'unsat-fast') {
                if (triedHigh2) break;
                const r2 = coreAttempt(12, cap2, 7331 + 12 * 29 + stage * 7919, 'agree', attDl, dfsCap2);
                if (r2 === 'solved') break;
                break;
              }
            }
          }
        }
        if (!solution) {
          if (workNow() > dfsDeadlineW) {
            status = 'timeout';
          } else {
            plainDfsW0 = workNow();
            solver.nodeCap = solver.nodes + (area >= 3600 ? 45000 : 40000);
            let okDfs = false;
            try { okDfs = dfs(allLines); } catch (e) {
              if (e.code !== 'SLICE') throw e;
              status = 'timeout';
            }
            solver.nodeCap = Infinity;
            diag.dfsWork += workNow() - plainDfsW0;
            plainDfsW0 = 0;
            if (okDfs) status = 'solved';
          }
        }
      }
    }
  } catch (e) {
    if (plainDfsW0) { diag.dfsWork += workNow() - plainDfsW0; plainDfsW0 = 0; }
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
    let fillBeliefs = beliefsL;
    if (!fillBeliefs && workNow() < deadlineW - 500) {
      const bpBest = computeBeliefs(w, h, rowClues, colClues, base, 60, 0.7, deadlineW - 300);
      if (bpBest && bpBest.roundsUsed > 0) fillBeliefs = bpBest.L;
    }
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
    const mc2W0 = workNow();
    const climbed = minConflicts(g01, w, h, rowClues, colClues, fillBeliefs, seed ^ 0x77, deadlineW, clamp(Math.round(area * 2.5), 3000, 12000));
    diag.mc2Work = workNow() - mc2W0;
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
  if (!verified && mcBest && mcBest.violation < violation) {
    violation = mcBest.violation;
  }
  return {
    grid: outGrid,
    solved: verified,
    status,
    nodes: solver.nodes,
    work: workNow() - t0,
    bestKnown: solver.bestKnown,
    violation,
    area,
    diag,
    warm: {
      beliefsL,
      bpRoundsUsed,
      bestGrid01: mcBest?.grid01 ?? null,
      bestViolation: mcBest?.violation ?? violation,
      stage: stage + 1,
      crState,
    },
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
  const fromDir = (dir) => {
    const before = out.length;
    discoverFromDir(dir, out);
    if (out.length === before && fs.existsSync(dir)) {
      // Loose puzzle files directly in the input directory (e.g. p1.txt).
      for (const f of fs.readdirSync(dir).filter((f) => f.endsWith('.txt')).sort()) {
        out.push({ id: instanceIdFor(path.join(dir, f)), file: path.join(dir, f) });
      }
    }
  };
  if (argvPaths.length) {
    for (const p of argvPaths) {
      const abs = path.resolve(p);
      if (!fs.existsSync(abs)) { console.error('skip missing path:', p); continue; }
      if (fs.statSync(abs).isDirectory()) fromDir(abs);
      else out.push({ id: instanceIdFor(abs), file: abs });
    }
    return out;
  }
  if (process.env.INPUT_DIR) { fromDir(path.resolve(process.env.INPUT_DIR)); return out; }
  // Grader layout first (/bot/in with p1..p10 dirs), then common fallbacks.
  for (const dir of ['/bot/in', '/input', path.resolve('./in'), path.resolve('./input')]) {
    fromDir(dir);
    if (out.length) return out;
  }
  const single = path.resolve('./puzzle.txt');
  if (fs.existsSync(single)) out.push({ id: 'puzzle', file: single });
  return out;
}

function outputBases() {
  if (process.env.OUTPUT_DIR) return [path.resolve(process.env.OUTPUT_DIR)];
  const bases = [];
  if (fs.existsSync('/bot')) bases.push('/bot/out');
  bases.push('/output', path.resolve('./output'));
  return bases;
}

function writeOutputs(id, text, alsoRoot = false) {
  let lastErr = null;
  let written = null;
  for (const base of outputBases()) {
    try {
      fs.mkdirSync(base, { recursive: true });
      // Flat grader layout: <out>/<id>.txt (e.g. /bot/out/p1.txt).
      fs.writeFileSync(path.join(base, id + '.txt'), text);
      const dir = path.join(base, id);
      fs.mkdirSync(dir, { recursive: true });
      for (const name of CONFIG.OUTPUT_FILES) fs.writeFileSync(path.join(dir, name), text);
      if (alsoRoot) {
        for (const name of CONFIG.OUTPUT_FILES) fs.writeFileSync(path.join(base, name), text);
      }
      written = dir;
      if (process.env.OUTPUT_DIR) break;
    } catch (e) {
      lastErr = e;
    }
  }
  if (!written) throw lastErr;
  return written;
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
  const totalBudget = CONFIG.TOTAL_WORK;
  const start = workNow();
  // Hard global cap: solving must end by solveGlobalDeadlineW; the last
  // 1200 work units of the budget are reserved for writing outputs. The
  // first pass is capped
  // at ~66% of the budget so hard puzzles keep a large retry reserve;
  // retries warm-start from beliefs/best grid and escalate search caps.
  const solveGlobalDeadlineW = start + totalBudget - 1200;
  const firstPassDeadlineW = start + Math.round(totalBudget * 0.88) - 1200;
  const minSlice = (area) => clamp(Math.round(area * 0.55), 900, 3500);
  const weight = (area) => area;
  const entries = [];
  // Kill-safety: write a valid fallback grid for every puzzle before any
  // solving, so an external timeout can never leave a missing output.
  for (const inst of parsed) {
    try {
      const line = lineSolveOnly(inst.w, inst.h, inst.rowClues, inst.colClues);
      writeOutputs(inst.id, gridToText(line.grid, inst.w, inst.h), parsed.length === 1);
    } catch {}
  }
  parsed.forEach((inst, i) => {
    const now = workNow();
    const remaining = Math.max(0, firstPassDeadlineW - now);
    const laterReserve = parsed.slice(i + 1).reduce((sum, q) => sum + minSlice(q.area), 0);
    const sumW = parsed.slice(i).reduce((sum, q) => sum + weight(q.area), 0);
    const softCap = clamp(Math.round(inst.area * 4.5), 2600, 22000);
    let slice = sumW > 0 ? (remaining * weight(inst.area)) / sumW : remaining;
    slice = clamp(slice, Math.min(minSlice(inst.area), remaining), softCap);
    slice = Math.min(slice, Math.max(0, remaining - laterReserve));
    if (slice < 150) slice = Math.min(150, remaining);
    const deadlineW = now + slice;
    let result;
    try {
      result = solvePuzzle(inst.w, inst.h, inst.rowClues, inst.colClues, { deadlineW });
    } catch (e) {
      console.error(`[${inst.id}] solver error: ${e.message}; writing line-solve fallback`);
      const line = lineSolveOnly(inst.w, inst.h, inst.rowClues, inst.colClues);
      result = { grid: line.grid, solved: false, status: 'fallback', nodes: 0, work: workNow() - now, violation: -1, diag: {} };
    }
    entries.push({ inst, result });
    const text = gridToText(result.grid, inst.w, inst.h);
    const dir = writeOutputs(inst.id, text, parsed.length === 1);
    const d = result.diag || {};
    console.error(
      `[${inst.id}] ${inst.w}x${inst.h} status=${result.status} solved=${result.solved} ` +
      `nodes=${result.nodes} work=${result.work} violation=${result.violation} ` +
      `bp=${d.bpWork ?? 0} mc=${d.mcWork ?? 0} dfs=${d.dfsWork ?? 0} core=${d.coreNodes ?? 0} mc2=${d.mc2Work ?? 0} -> ${dir}`,
    );
  });
  // Retry rounds: concentrate leftover budget on unsolved puzzles, weighted
  // by size and closeness (low violation = closer to solved). Warm state
  // (beliefs + best grid) carries over so retries escalate instead of redo.
  for (let attempt = 1; attempt <= 6; attempt++) {
    const unsolved = entries
      .filter((e) => !e.result.solved)
      .sort((a, b) => (a.result.violation - b.result.violation) || (b.inst.area - a.inst.area));
    if (!unsolved.length) break;
    const remaining0 = solveGlobalDeadlineW - workNow();
    if (remaining0 < 1000) break;
    const weights = unsolved.map((e) =>
      weight(e.inst.area) * clamp(24 / ((e.result.violation >= 0 ? e.result.violation : 60) + 6), 0.35, 2.5));
    const sumW = weights.reduce((s, x) => s + x, 0);
    let progressed = false;
    for (let k = 0; k < unsolved.length; k++) {
      const entry = unsolved[k];
      const remaining = solveGlobalDeadlineW - workNow();
      if (remaining < 900) break;
      let slice = clamp(Math.round((remaining0 * weights[k]) / sumW), 1800, remaining);
      // Near-misses (violation <= 20) get a guaranteed exact-repair slice.
      if (entry.result.violation >= 0 && entry.result.violation <= 20) slice = Math.max(slice, Math.min(2600, remaining));
      const seed = (hashSeed(entry.inst.id) + attempt * 100003) >>> 0;
      let result2;
      try {
        result2 = solvePuzzle(entry.inst.w, entry.inst.h, entry.inst.rowClues, entry.inst.colClues, {
          deadlineW: workNow() + slice,
          seed,
          warm: entry.result.warm ?? null,
        });
      } catch (e) {
        console.error(`[${entry.inst.id}] retry error: ${e.message}`);
        continue;
      }
      const improved = result2.solved || result2.violation < entry.result.violation;
      console.error(
        `[${entry.inst.id}] retry${attempt} status=${result2.status} solved=${result2.solved} ` +
        `work=${result2.work} violation=${result2.violation} improved=${improved}`,
      );
      if (improved) {
        entry.result = result2;
        progressed = true;
        writeOutputs(entry.inst.id, gridToText(result2.grid, entry.inst.w, entry.inst.h), parsed.length === 1);
      } else if (result2.warm) {
        // Keep the escalated warm state even when the grid did not improve.
        entry.result.warm = result2.warm;
      }
    }
    if (!progressed && attempt >= 3) break;
  }
  console.error(`total work=${workNow() - start} puzzles=${parsed.length} budgetWork=${totalBudget}`);
}

const isMain = process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href;
if (isMain) main();
