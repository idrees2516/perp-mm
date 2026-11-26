// Laya System-1 decision core — browser port of the Rust `laya` crate
// (crates/laya): a non-autoregressive, typed-question decision engine.
//
// What Laya is (the open Apache-2.0 System-1 model, convaiinnovations /
// NandhaKishorM — github.com/NandhaKishorM/laya): you give it a state
// and typed questions (choice / score / yes-no), it answers every one
// in a SINGLE forward pass with calibrated probabilities. No text
// generation, no autoregressive decoding — decisions, not chat.
//
// This port keeps the core components structurally identical to the
// Rust crate:
//   Encoder  — numeric projection + hashed token bag + fusion → ONE
//              shared representation r (the "read the state once" pass)
//   Heads    — typed decision heads over [r | q_emb]: K-way softmax
//              (choice), sigmoid (score), 2-way (bool)
//   Router   — schema→head routing + batch grouping that shares the
//              encoder pass (predictBatch answers N requests with one
//              encoding each)
//   Calib    — per-head temperature + 10-bin reliability diagram, ECE
//              tracked on every learn
//   Distill  — learn()/fit(): one state read → every target's gradient
//              → ONE Adam step (online distillation)
//
// The Rust/TS pair is deliberately numerically parallel: the browser
// panel runs the same decisions the `rl::guided` loop trains.

import { Rng } from "@/lib/engine/math";

// ---------------------------------------------------------------- consts

export const TOK_BUCKETS = 256;
export const H1 = 24; // fusion layer
export const H = 16; // shared representation
export const Q = 8; // per-question embedding

/** FNV-1a 64 (as BigInt) — the token hashing trick. */
function fnv1a(bytes: string): bigint {
  let h = 0xcbf29ce484222325n;
  for (let i = 0; i < bytes.length; i++) {
    h ^= BigInt(bytes.charCodeAt(i));
    h = (h * 0x100000001b3n) & 0xffffffffffffffffn;
  }
  return h;
}

// ---------------------------------------------------------------- types

export type Kind = "choice" | "score" | "bool";

export interface Question {
  id: string;
  prompt: string;
  kind: Kind;
  labels: string[];
}

export const kOf = (q: Question): number =>
  q.kind === "choice" ? q.labels.length : q.kind === "bool" ? 2 : 1;

export type Target =
  | { t: "label"; i: number }
  | { t: "soft"; d: number[] }
  | { t: "value"; v: number };

export function distOf(t: Target, k: number): number[] {
  if (t.t === "label") {
    const d = new Array<number>(k).fill(0);
    if (t.i < k) d[t.i] = 1;
    return d;
  }
  if (t.t === "soft") {
    const d = new Array<number>(k).fill(0);
    for (let i = 0; i < Math.min(k, t.d.length); i++) d[i] = t.d[i];
    const s = d.reduce((a, b) => a + b, 0);
    return s > 1e-12 ? d.map((x) => x / s) : d;
  }
  return [Math.min(1, Math.max(0, t.v))];
}

export interface StateView {
  x: number[];
  tokens: string[];
}

export interface Answer {
  qid: string;
  kind: Kind;
  probs: number[];
  chosen: number;
  confidence: number;
}

export interface Decision {
  answers: Answer[];
  latencyUs: number;
  ece: number[];
  accuracy: number[];
  tau: number[];
}

// ---------------------------------------------------------------- affine

class Affine {
  gw: number[][] = [];
  gb: number[] = [];

  constructor(
    public r: number,
    public c: number,
    scale: number,
    rng: Rng,
    public w: number[][] = Array.from({ length: r }, () =>
      Array.from({ length: c }, () => (rng.uniform() * 2 - 1) * scale),
    ),
    public b: number[] = new Array<number>(r).fill(0),
  ) {
    this.gw = Array.from({ length: r }, () => new Array<number>(c).fill(0));
    this.gb = new Array<number>(r).fill(0);
  }

  forward(x: number[]): number[] {
    const y = this.b.slice();
    for (let i = 0; i < this.r; i++) {
      let acc = y[i];
      const row = this.w[i];
      for (let j = 0; j < this.c; j++) acc += row[j] * x[j];
      y[i] = acc;
    }
    return y;
  }

  /** accumulate grads from dy (input x); returns dx. */
  backward(dy: number[], x: number[]): number[] {
    const dx = new Array<number>(this.c).fill(0);
    for (let i = 0; i < this.r; i++) {
      const d = dy[i];
      if (d === 0) continue;
      this.gb[i] += d;
      const row = this.w[i];
      const grow = this.gw[i];
      for (let j = 0; j < this.c; j++) {
        grow[j] += d * x[j];
        dx[j] += row[j] * d;
      }
    }
    return dx;
  }

  zeroGrads() {
    for (let i = 0; i < this.r; i++) {
      this.gw[i].fill(0);
      this.gb[i] = 0;
    }
  }
}

function softmax(z: number[]): number[] {
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / (s > 1e-12 ? s : 1));
}

function sigmoid(z: number): number {
  return z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z));
}

const logsafe = (p: number) => Math.log(Math.max(p, 1e-12));

// ---------------------------------------------------------------- adam

/** Flat-block Adam over the whole parameter vector (mirrors laya::net). */
class Adam {
  private m: number[] = [];
  private v: number[] = [];
  private t = 0;
  private cursor = 0;
  constructor(public lr: number) {}

  ensure(total: number) {
    if (this.m.length !== total) {
      this.m = new Array<number>(total).fill(0);
      this.v = new Array<number>(total).fill(0);
      this.t = 0;
      this.cursor = 0;
    }
  }

  block(w: number[], g: number[]) {
    for (let i = 0; i < w.length; i++) {
      const idx = this.cursor + i;
      if (idx >= this.m.length) break;
      this.m[idx] = 0.9 * this.m[idx] + 0.1 * g[i];
      this.v[idx] = 0.999 * this.v[idx] + 0.001 * g[i] * g[i];
      const mhat = this.m[idx] / (1 - 0.9 ** (this.t + 1));
      const vhat = this.v[idx] / (1 - 0.999 ** (this.t + 1));
      w[i] -= this.lr * (mhat / (Math.sqrt(vhat) + 1e-8));
    }
    this.cursor += w.length;
  }

  finishPass(): boolean {
    this.t++;
    const ok = this.cursor === this.m.length;
    this.cursor = 0;
    return ok;
  }
}

// ---------------------------------------------------------------- encoder

interface EncFwd {
  h0: number[];
  r: number[];
}

export class Encoder {
  wNum: Affine;
  wTok: Affine; // token bag: H1 rows × TOK_BUCKETS cols
  w2: Affine;

  constructor(nIn: number, rng: Rng) {
    this.wNum = new Affine(H1, nIn, Math.sqrt(2 / Math.max(nIn, 1)), rng);
    this.wTok = new Affine(H1, TOK_BUCKETS, Math.sqrt(2 / TOK_BUCKETS) * 0.25, rng);
    this.w2 = new Affine(H, H1, Math.sqrt(2 / H1), rng);
  }

  /** The ONE state read per decision. */
  forward(x: number[], tokens: string[]): EncFwd {
    const u = this.wNum.forward(x);
    const nTok = Math.max(tokens.length, 1);
    for (let i = 0; i < H1; i++) {
      let acc = 0;
      for (const tok of tokens) {
        const bucket = Number(fnv1a(tok) % BigInt(TOK_BUCKETS));
        acc += this.wTok.w[i][bucket];
      }
      u[i] += acc / nTok;
    }
    const h0 = u.map(Math.tanh);
    const r = this.w2.forward(h0).map(Math.tanh);
    return { h0, r };
  }

  /** Backward given dr; accumulates into the grad stores. */
  backward(x: number[], tokens: string[], h0: number[], r: number[], dr: number[]): void {
    const dz2 = dr.map((d, i) => d * (1 - r[i] * r[i]));
    const dh0 = this.w2.backward(dz2, h0);
    const du = dh0.map((d, i) => d * (1 - h0[i] * h0[i]));
    this.wNum.backward(du, x);
    const nTok = Math.max(tokens.length, 1);
    for (let i = 0; i < H1; i++) {
      const g = du[i] / nTok;
      if (g === 0) continue;
      for (const tok of tokens) {
        const bucket = Number(fnv1a(tok) % BigInt(TOK_BUCKETS));
        this.wTok.gw[i][bucket] += g;
      }
    }
  }

  zeroGrads() {
    this.wNum.zeroGrads();
    this.wTok.zeroGrads();
    this.w2.zeroGrads();
  }
}

// ---------------------------------------------------------------- heads

class Head {
  lastLoss = 0;
  constructor(public q: Question, public w: Affine, public tau: number) {}

  k(): number {
    return kOf(this.q);
  }

  forward(r: number[], qemb: number[]): number[] {
    const y = [...r, ...qemb];
    const z = this.w.forward(y).map((v) => v / Math.max(this.tau, 1e-3));
    return this.q.kind === "score" ? [sigmoid(z[0])] : softmax(z);
  }

  /** accumulate head grads; returns grads on [r | qemb] + the CE loss. */
  backward(r: number[], qemb: number[], t: number[]): { packed: number[]; loss: number } {
    const probs = this.forward(r, qemb);
    const k = this.k();
    const y = [...r, ...qemb];
    const dz: number[] = [];
    let loss = 0;
    for (let i = 0; i < k; i++) {
      const p = probs[i] ?? 0;
      const tk = t[i] ?? 0;
      loss -= tk * logsafe(p);
      dz.push((p - tk) / Math.max(this.tau, 1e-3));
    }
    const dy = this.w.backward(dz, y);
    this.lastLoss = loss;
    return { packed: dy, loss };
  }

  answer(probs: number[]): Answer {
    let chosen = 0;
    if (this.q.kind === "score") {
      chosen = probs[0] >= 0.5 ? 1 : 0;
    } else {
      let bp = -Infinity;
      for (let i = 0; i < probs.length; i++) {
        if (probs[i] > bp) {
          bp = probs[i];
          chosen = i;
        }
      }
    }
    const confidence = this.q.kind === "score" ? Math.abs(2 * probs[0] - 1) : probs[chosen] ?? 0;
    return { qid: this.q.id, kind: this.q.kind, probs, chosen, confidence };
  }
}

// ---------------------------------------------------------------- calibration

export class Calib {
  bins: [number, number, number][] = Array.from({ length: 10 }, () => [0, 0, 0]);
  tau = 1;
  n = 0;

  record(conf: number, correct: number) {
    conf = Math.min(1, Math.max(0, conf));
    correct = Math.min(1, Math.max(0, correct));
    const b = Math.min(9, Math.max(0, Math.floor(conf * 10)));
    this.bins[b][0]++;
    this.bins[b][1] += conf;
    this.bins[b][2] += correct;
    this.n++;
    // quiet temperature controller every 128 examples (mirrors the crate)
    if (this.n >= 128 && this.n % 128 === 0) {
      let n = 0;
      let cf = 0;
      let cc = 0;
      for (let i = 5; i < 10; i++) {
        n += this.bins[i][0];
        cf += this.bins[i][1];
        cc += this.bins[i][2];
      }
      if (n >= 32) {
        const err = cf / n - cc / n;
        if (Math.abs(err) > 0.05) {
          this.tau = Math.min(4, Math.max(0.5, this.tau + 0.05 * Math.sign(err)));
        }
      }
    }
  }

  ece(): number {
    const total = this.bins.reduce((a, [n]) => a + n, 0);
    if (total === 0) return 0;
    let ece = 0;
    for (const [n, s, k] of this.bins) {
      if (n === 0) continue;
      ece += (n / total) * Math.abs(k / n - s / n);
    }
    return ece;
  }

  accuracy(): number {
    let n = 0;
    let k = 0;
    for (const [c, , s] of this.bins) {
      n += c;
      k += s;
    }
    return n === 0 ? 0 : k / n;
  }

  reliability(): Array<{ bin: number; conf: number; acc: number }> {
    return this.bins.map(([n, s, k], i) => ({
      bin: (i + 0.5) / 10,
      conf: n === 0 ? 0 : s / n,
      acc: n === 0 ? 0 : k / n,
    }));
  }
}

// ---------------------------------------------------------------- engine

export interface LayaStats {
  decisions: number;
  learnSteps: number;
  meanLatencyUs: number;
  maxLatencyUs: number;
}

/** The Laya engine: decide / learn / fit. */
export class Laya {
  enc: Encoder;
  qemb: number[][];
  qembG: number[][];
  heads: Head[];
  calib: Calib[];
  stats: LayaStats = { decisions: 0, learnSteps: 0, meanLatencyUs: 0, maxLatencyUs: 0 };
  private opt = new Adam(1e-3);

  constructor(nIn: number, questions: Question[], rng: Rng) {
    this.enc = new Encoder(nIn, rng);
    this.qemb = questions.map(() => Array.from({ length: Q }, () => rng.uniform() * 0.2 - 0.1));
    this.qembG = questions.map(() => new Array<number>(Q).fill(0));
    const d = H + Q;
    this.heads = questions.map((q) => new Head(q, new Affine(kOf(q), d, Math.sqrt(2 / d) * 0.5, rng), 1));
    this.calib = questions.map(() => new Calib());
    this.opt.ensure(this.totalParams());
  }

  private totalParams(): number {
    let t = this.enc.wNum.r * this.enc.wNum.c + this.enc.wNum.r;
    t += this.enc.wTok.r * this.enc.wTok.c;
    t += this.enc.w2.r * this.enc.w2.c + this.enc.w2.r;
    t += this.qemb.length * Q;
    for (const h of this.heads) t += h.w.r * h.w.c + h.w.r;
    return t;
  }

  nIn(): number {
    return this.enc.wNum.c;
  }

  questions(): Question[] {
    return this.heads.map((h) => h.q);
  }

  headIndex(qid: string): number {
    return this.heads.findIndex((h) => h.q.id === qid);
  }

  private observe(us: number) {
    this.stats.decisions++;
    const n = this.stats.decisions;
    this.stats.meanLatencyUs += (us - this.stats.meanLatencyUs) / n;
    if (us > this.stats.maxLatencyUs) this.stats.maxLatencyUs = us;
  }

  /** One decision: read the state ONCE, answer every question in the pass. */
  decide(state: StateView): Decision {
    const t0 = performance.now();
    const { r } = this.enc.forward(state.x, state.tokens);
    const answers = this.heads.map((h, i) => h.answer(h.forward(r, this.qemb[i])));
    const us = (performance.now() - t0) * 1000;
    this.observe(us);
    return {
      answers,
      latencyUs: us,
      ece: this.calib.map((c) => c.ece()),
      accuracy: this.calib.map((c) => c.accuracy()),
      tau: this.heads.map((h) => h.tau),
    };
  }

  /** Batch: one encoding per request, all questions answered (the Laya
   * predict_batch sharing semantics). */
  predictBatch(reqs: Array<{ state: StateView; questions: Question[] }>): Answer[][] {
    const t0 = performance.now();
    const out = reqs.map((req) => {
      const { r } = this.enc.forward(req.state.x, req.state.tokens);
      return req.questions
        .map((q) => this.heads.findIndex((h) => h.q.id === q.id))
        .filter((i) => i >= 0)
        .map((i) => this.heads[i].answer(this.heads[i].forward(r, this.qemb[i])));
    });
    this.observe((performance.now() - t0) * 1000);
    return out;
  }

  /** Online distillation: one state read, all targets' grads, one Adam step. */
  learn(state: StateView, targets: Array<[number, Target]>): number {
    this.zeroGrads();
    const loss = this.accumulate(state, targets);
    this.optStep();
    this.stats.learnSteps++;
    return loss;
  }

  /** Batch fitting (mean grads, one step per epoch). */
  fit(examples: Array<[StateView, Array<[number, Target]>]>, epochs: number): number[] {
    const losses: number[] = [];
    for (let e = 0; e < epochs; e++) {
      this.zeroGrads();
      let l = 0;
      for (const [state, targets] of examples) l += this.accumulate(state, targets);
      const n = Math.max(examples.length, 1);
      this.scaleGrads(1 / n);
      this.optStep();
      this.stats.learnSteps++;
      losses.push(l / n);
    }
    return losses;
  }

  private accumulate(state: StateView, targets: Array<[number, Target]>): number {
    const { h0, r } = this.enc.forward(state.x, state.tokens);
    let loss = 0;
    const dr = new Array<number>(H).fill(0);
    for (const [hi, target] of targets) {
      const head = this.heads[hi];
      const k = head.k();
      const t = distOf(target, k);
      const qeV = this.qemb[hi];
      const { packed, loss: hl } = head.backward(r, qeV, t);
      loss += hl;
      for (let i = 0; i < H; i++) dr[i] += packed[i] ?? 0;
      for (let i = 0; i < Q; i++) this.qembG[hi][i] += packed[H + i] ?? 0;
      // calibration bookkeeping on the trained example
      const probs = head.forward(r, qeV);
      if (head.q.kind === "score") {
        const p = probs[0];
        this.calib[hi].record(Math.abs(2 * p - 1), 1 - Math.abs(p - t[0]));
      } else {
        let chosen = 0;
        let bp = -Infinity;
        for (let i = 0; i < probs.length; i++) {
          if (probs[i] > bp) {
            bp = probs[i];
            chosen = i;
          }
        }
        this.calib[hi].record(probs[chosen] ?? 0, t[Math.min(chosen, t.length - 1)] ?? 0);
      }
      head.tau = this.calib[hi].tau;
    }
    this.enc.backward(state.x, state.tokens, h0, r, dr);
    return loss;
  }

  private zeroGrads() {
    this.enc.zeroGrads();
    this.qembG.forEach((g) => g.fill(0));
    this.heads.forEach((h) => h.w.zeroGrads());
  }

  private scaleGrads(k: number) {
    const mul = (arr: number[]) => {
      for (let i = 0; i < arr.length; i++) arr[i] *= k;
    };
    this.qembG.forEach(mul);
    for (let i = 0; i < this.enc.wNum.r; i++) mul(this.enc.wNum.gw[i]);
    mul(this.enc.wNum.gb);
    for (let i = 0; i < this.enc.wTok.r; i++) mul(this.enc.wTok.gw[i]);
    for (let i = 0; i < this.enc.w2.r; i++) mul(this.enc.w2.gw[i]);
    mul(this.enc.w2.gb);
    for (const h of this.heads) {
      for (let i = 0; i < h.w.r; i++) mul(h.w.gw[i]);
      mul(h.w.gb);
    }
  }

  private optStep() {
    this.opt.ensure(this.totalParams());
    // fixed block order: wNum, wTok, w2, qemb, heads
    for (let i = 0; i < this.enc.wNum.r; i++) this.opt.block(this.enc.wNum.w[i], this.enc.wNum.gw[i]);
    this.opt.block(this.enc.wNum.b, this.enc.wNum.gb);
    for (let i = 0; i < this.enc.wTok.r; i++) this.opt.block(this.enc.wTok.w[i], this.enc.wTok.gw[i]);
    for (let i = 0; i < this.enc.w2.r; i++) this.opt.block(this.enc.w2.w[i], this.enc.w2.gw[i]);
    this.opt.block(this.enc.w2.b, this.enc.w2.gb);
    for (let i = 0; i < this.qemb.length; i++) this.opt.block(this.qemb[i], this.qembG[i]);
    for (const h of this.heads) {
      for (let i = 0; i < h.w.r; i++) this.opt.block(h.w.w[i], h.w.gw[i]);
      this.opt.block(h.w.b, h.w.gb);
    }
    this.opt.finishPass();
  }
}

// ---------------------------------------------------------------- market

export const REGIME_LABELS = ["calm", "chop", "trend", "jumpy"];
export const ACTION_LABELS = ["keep", "widen", "tighten", "skew+", "skew-", "size+", "size-"];

/** The question set — EXACTLY the RL action semantics of tuneEnv. */
export const QUESTIONS: Question[] = [
  { id: "regime", prompt: "Which microstructure regime is this market in?", kind: "choice", labels: [...REGIME_LABELS] },
  { id: "widen_quotes", prompt: "Should quotes be wider than the reference right now?", kind: "bool", labels: ["yes", "no"] },
  { id: "lean_passive", prompt: "Should we lean passive (pull size / wait out the flow)?", kind: "bool", labels: ["yes", "no"] },
  { id: "toxicity", prompt: "How toxic is the current order flow (adverse-selection risk)?", kind: "score", labels: [""] },
  { id: "inv_pressure", prompt: "How much inventory pressure is on the book?", kind: "score", labels: [""] },
  { id: "action", prompt: "Which tuning adjustment should the policy take?", kind: "choice", labels: [...ACTION_LABELS] },
];

/** Market state from the TuneEnv 8-dim observation (field-named mirror
 * of crates/laya/src/market.rs). */
export interface MarketState {
  sigmaRatio: number;
  imbalance: number;
  invNorm: number;
  spread: number;
  ofi: number;
  microDisp: number;
  jump: boolean;
  tLeft: number;
  venue: string;
  sym: string;
}

export function marketFromObs(obs: number[], venue: string, sym: string): MarketState {
  const g = (i: number) => obs[i] ?? 0;
  return {
    sigmaRatio: g(0),
    imbalance: g(1),
    invNorm: g(2),
    spread: g(3),
    ofi: g(4),
    microDisp: g(5),
    jump: g(6) >= 0.5,
    tLeft: g(7),
    venue,
    sym,
  };
}

export function viewOf(s: MarketState): StateView {
  return {
    x: [s.sigmaRatio, s.imbalance, s.invNorm, s.spread, s.ofi, s.microDisp, s.jump ? 1 : 0, s.tLeft],
    tokens: [`venue=${s.venue}`, `sym=${s.sym}`, "family=perp"],
  };
}

export interface AdvisorOut {
  regime: number;
  regimeProbs: number[];
  widen: boolean;
  widenP: number;
  lean: boolean;
  leanP: number;
  toxicity: number;
  invPressure: number;
  action: number;
  actionProbs: number[];
  actionConf: number;
  latencyUs: number;
  answers: Answer[];
}

/** The inverse of a multiplicative nudge (widen↔tighten, skew±, size±) —
 * the hindsight counterpart of a nudge that hurt. */
export function inverseAction(a: number): number {
  return [0, 2, 1, 4, 3, 6, 5][Math.min(6, Math.max(0, a))];
}

/** The market-domain Laya deployment (mirror of MarketAdvisor). */
export class MarketAdvisor {
  laya: Laya;
  private hiRegime = 0;
  private hiWiden = 1;
  private hiLean = 2;
  private hiTox = 3;
  private hiInv = 4;
  private hiAction = 5;

  constructor(seed: bigint | number = 20261122n) {
    this.laya = new Laya(8, QUESTIONS, new Rng(BigInt(seed)));
  }

  /** One decision: single forward pass over the whole question set. */
  decide(state: MarketState): AdvisorOut {
    const view = viewOf(state);
    const d = this.laya.decide(view);
    const get = (id: string) => d.answers.find((a) => a.qid === id)!;
    const regimeA = get("regime");
    const widenA = get("widen_quotes");
    const leanA = get("lean_passive");
    const tox = get("toxicity");
    const inv = get("inv_pressure");
    const act = get("action");
    return {
      regime: regimeA.chosen,
      regimeProbs: regimeA.probs.slice(),
      widen: widenA.chosen === 0,
      widenP: widenA.probs[0] ?? 0.5,
      lean: leanA.chosen === 0,
      leanP: leanA.probs[0] ?? 0.5,
      toxicity: tox.probs[0] ?? 0,
      invPressure: inv.probs[0] ?? 0,
      action: Math.min(6, act.chosen),
      actionProbs: act.probs.slice(),
      actionConf: act.confidence,
      latencyUs: d.latencyUs,
      answers: d.answers,
    };
  }

  /** Distill a realized transition (labels from what ACTUALLY happened
   * next — mirror of learn_from_transition incl. the inverse-nudge
   * hindsight rule). */
  learnFromTransition(prev: MarketState, next: MarketState, actionTaken: number, reward: number): number {
    const regimeLabel =
      next.jump || next.sigmaRatio > 1.6
        ? 3
        : Math.abs(next.sigmaRatio) < 0.35 && Math.abs(next.ofi) < 0.8
          ? 0
          : Math.abs(next.imbalance) > 0.55
            ? 2
            : 1;
    const widenLabel = Math.abs(next.sigmaRatio - prev.sigmaRatio) > 0.25 || next.jump ? 0 : 1;
    const leanLabel = Math.abs(next.ofi) > 1 || Math.abs(next.microDisp) > 1 ? 0 : 1;
    const toxLabel = Math.min(1, Math.abs(next.ofi) / 2);
    const invLabel = Math.min(1, Math.abs(next.invNorm));
    const actionLabel = reward >= 0 ? Math.min(6, actionTaken) : inverseAction(actionTaken);
    return this.laya.learn(viewOf(prev), [
      [this.hiRegime, { t: "label", i: regimeLabel }],
      [this.hiWiden, { t: "label", i: widenLabel }],
      [this.hiLean, { t: "label", i: leanLabel }],
      [this.hiTox, { t: "value", v: toxLabel }],
      [this.hiInv, { t: "value", v: invLabel }],
      [this.hiAction, { t: "label", i: actionLabel }],
    ]);
  }

  /** Desk-legible decision lines. */
  describe(state: MarketState, out: AdvisorOut): string[] {
    return [
      `regime: ${REGIME_LABELS[out.regime]} (${(100 * out.regimeProbs[out.regime]).toFixed(0)}%) — σ-ratio ${state.sigmaRatio >= 0 ? "+" : ""}${state.sigmaRatio.toFixed(2)}, imbalance ${state.imbalance >= 0 ? "+" : ""}${state.imbalance.toFixed(2)}, jump ${state.jump}`,
      `widen quotes: ${out.widen ? "yes" : "no"} (p=${out.widenP.toFixed(2)}) · lean passive: ${out.lean ? "yes" : "no"} (p=${out.leanP.toFixed(2)})`,
      `toxicity ${out.toxicity.toFixed(2)} · inv-pressure ${out.invPressure.toFixed(2)}`,
      `action prior: ${ACTION_LABELS[out.action]} (${(100 * out.actionConf).toFixed(0)}% conf) · ${out.latencyUs.toFixed(0)} µs single pass`,
    ];
  }
}
