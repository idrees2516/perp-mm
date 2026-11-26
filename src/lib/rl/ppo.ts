// PPO for market-making tuning — a faithful browser port of the Rust
// `rl` crate (crates/rl: mat.rs / mlp.rs / ppo.rs): affine layers, manual
// backprop, Adam with global-norm gradient clipping, an actor-critic MLP
// (obs -> tanh H -> tanh H -> {softmax(7), value}) and the PPO-clip
// objective with GAE-lambda advantages. Zero dependencies.

import { Rng } from "@/lib/engine/math";

// ------------------------------------------------------------------ affine

export class Affine {
  w: number[][];
  b: number[];
  gw: number[][];
  gb: number[];

  constructor(nIn: number, nOut: number, rng: Rng) {
    // orthogonal-ish scaled init (He/Xavier hybrid; matches the Rust crate)
    const scale = Math.sqrt(2 / Math.max(nIn, 1));
    this.w = Array.from({ length: nOut }, () =>
      Array.from({ length: nIn }, () => (rng.uniform() * 2 - 1) * scale),
    );
    this.b = Array.from({ length: nOut }, () => 0);
    this.gw = Array.from({ length: nOut }, () => Array.from({ length: nIn }, () => 0));
    this.gb = Array.from({ length: nOut }, () => 0);
  }

  forward(x: number[]): number[] {
    const out = new Array<number>(this.b.length);
    for (let o = 0; o < this.b.length; o++) {
      let acc = this.b[o];
      const row = this.w[o];
      for (let i = 0; i < row.length; i++) acc += row[i] * x[i];
      out[o] = acc;
    }
    return out;
  }

  /** Accumulate parameter grads from dOut; return dInput. */
  backward(dout: number[], x: number[]): number[] {
    const gx = new Array<number>(this.w[0]?.length ?? 0).fill(0);
    for (let o = 0; o < dout.length; o++) {
      const d = dout[o];
      if (d === 0) continue;
      this.gb[o] += d;
      const row = this.w[o];
      const grow = this.gw[o];
      for (let i = 0; i < row.length; i++) {
        gx[i] += row[i] * d;
        grow[i] += d * x[i];
      }
    }
    return gx;
  }

  zeroGrad() {
    for (let o = 0; o < this.gb.length; o++) {
      this.gb[o] = 0;
      this.gw[o].fill(0);
    }
  }

  scaleGrad(k: number) {
    for (let o = 0; o < this.gb.length; o++) {
      this.gb[o] *= k;
      for (let i = 0; i < this.gw[o].length; i++) this.gw[o][i] *= k;
    }
  }
}

// -------------------------------------------------------------------- adam

interface AdamSlot {
  m: number;
  v: number;
}

export class Adam {
  private slots: AdamSlot[][][] = []; // [layer][paramRow][paramCol]
  private bSlots: AdamSlot[][] = []; // [layer][out]
  t = 0;

  constructor(private lr: number) {}

  /** One Adam step over the given layers with global-norm grad clipping. */
  step(layers: Affine[], maxGradNorm: number) {
    // global grad norm over all weights + biases
    let sq = 0;
    for (const l of layers) {
      for (let o = 0; o < l.gb.length; o++) {
        sq += l.gb[o] * l.gb[o];
        for (let i = 0; i < l.gw[o].length; i++) sq += l.gw[o][i] * l.gw[o][i];
      }
    }
    const norm = Math.sqrt(sq);
    const scale = norm > maxGradNorm && norm > 0 ? maxGradNorm / norm : 1;
    this.t++;
    const b1 = 0.9;
    const b2 = 0.999;
    const lrT = (this.lr * Math.sqrt(1 - Math.pow(b2, this.t))) / (1 - Math.pow(b1, this.t));
    while (this.slots.length < layers.length) {
      this.slots.push([]);
      this.bSlots.push([]);
    }
    for (let li = 0; li < layers.length; li++) {
      const l = layers[li];
      while (this.slots[li].length < l.gb.length) {
        this.slots[li].push([]);
        this.bSlots[li].push({ m: 0, v: 0 });
      }
      for (let o = 0; o < l.gb.length; o++) {
        const bs = this.bSlots[li][o];
        const g = l.gb[o] * scale;
        bs.m = b1 * bs.m + (1 - b1) * g;
        bs.v = b2 * bs.v + (1 - b2) * g * g;
        l.b[o] -= (lrT * bs.m) / (Math.sqrt(bs.v) + 1e-8);
        const rowS = this.slots[li][o];
        while (rowS.length < l.gw[o].length) rowS.push({ m: 0, v: 0 });
        for (let i = 0; i < l.gw[o].length; i++) {
          const ws = rowS[i];
          const gw = l.gw[o][i] * scale;
          ws.m = b1 * ws.m + (1 - b1) * gw;
          ws.v = b2 * ws.v + (1 - b2) * gw * gw;
          l.w[o][i] -= (lrT * ws.m) / (Math.sqrt(ws.v) + 1e-8);
        }
      }
    }
  }
}

// ---------------------------------------------------------- actor-critic

export interface Nets {
  obs: number;
  hidden: number;
  actions: number;
}

export interface Fwd {
  probs: number[];
  value: number;
  entropy: number;
}

interface Cache {
  x: number[];
  h1: number[];
  h2: number[];
  probs: number[];
  value: number;
}

/** obs -> tanh(H) -> tanh(H) -> {softmax(actions), value}. */
export class ActorCritic {
  private l1: Affine;
  private l2: Affine;
  private pol: Affine;
  private val: Affine;
  private cache: Cache | null = null;

  constructor(public nets: Nets, rng: Rng) {
    this.l1 = new Affine(nets.obs, nets.hidden, rng);
    this.l2 = new Affine(nets.hidden, nets.hidden, rng);
    this.pol = new Affine(nets.hidden, nets.actions, rng);
    this.val = new Affine(nets.hidden, 1, rng);
  }

  forward(x: number[]): Fwd {
    const z1 = this.l1.forward(x);
    const h1 = z1.map(Math.tanh);
    const z2 = this.l2.forward(h1);
    const h2 = z2.map(Math.tanh);
    const logits = this.pol.forward(h2);
    const value = this.val.forward(h2)[0];
    // numerically stable softmax
    const m = Math.max(...logits);
    const exps = logits.map((l) => Math.exp(l - m));
    const z = exps.reduce((a, b) => a + b, 0);
    const probs = exps.map((e) => e / z);
    const entropy = -probs.reduce((a, p) => a + p * Math.log(Math.max(p, 1e-12)), 0);
    this.cache = { x: [...x], h1, h2, probs: [...probs], value };
    return { probs, value, entropy };
  }

  /** Sample an action from the current forward distribution. */
  sample(rng: Rng): number {
    const u = rng.uniform();
    let acc = 0;
    const p = this.cache!.probs;
    for (let i = 0; i < p.length; i++) {
      acc += p[i];
      if (u < acc) return i;
    }
    return p.length - 1;
  }

  /** Greedy action (evaluation). */
  argmax(): number {
    const p = this.cache!.probs;
    let best = 0;
    for (let i = 1; i < p.length; i++) if (p[i] > p[best]) best = i;
    return best;
  }

  /** One-sample PPO backward pass: accumulates gradients into the layers
   * (caller scales by minibatch count, then steps Adam). Returns
   * [clipFlag, ratio]. */
  backwardPpo(action: number, logpOld: number, adv: number, ret: number, clip: number, entCoef: number, vfCoef: number): [number, number] {
    const c = this.cache!;
    const logpNew = Math.log(Math.max(c.probs[action], 1e-12));
    const ratio = Math.exp(logpNew - logpOld);
    const clipped = adv >= 0 ? ratio > 1 + clip : ratio < 1 - clip;
    const coef = clipped ? 0 : -adv * ratio;

    // policy-head logits gradient (surr + entropy bonus)
    const entropy = -c.probs.reduce((a, p) => a + p * Math.log(Math.max(p, 1e-12)), 0);
    const dzPol = new Array<number>(this.nets.actions);
    for (let i = 0; i < this.nets.actions; i++) {
      const onehot = i === action ? 1 : 0;
      dzPol[i] = coef * (onehot - c.probs[i]) + entCoef * c.probs[i] * (Math.log(Math.max(c.probs[i], 1e-12)) + entropy);
    }
    const dzVal = [vfCoef * (c.value - ret)];

    // heads backward (both feed the shared trunk h2)
    const dh2 = this.pol.backward(dzPol, c.h2);
    const dh2v = this.val.backward(dzVal, c.h2);
    for (let i = 0; i < dh2.length; i++) dh2[i] += dh2v[i];
    // tanh'
    const dz2 = dh2.map((d, i) => d * (1 - c.h2[i] * c.h2[i]));
    const dh1 = this.l2.backward(dz2, c.h1);
    const dz1 = dh1.map((d, i) => d * (1 - c.h1[i] * c.h1[i]));
    this.l1.backward(dz1, c.x);
    return [Math.abs(ratio - 1) > clip ? 1 : 0, ratio];
  }

  layers(): Affine[] {
    return [this.l1, this.l2, this.pol, this.val];
  }

  zeroGrads() {
    for (const l of this.layers()) l.zeroGrad();
  }

  scaleGrads(k: number) {
    for (const l of this.layers()) l.scaleGrad(k);
  }
}

// -------------------------------------------------------------------- gae

/** GAE-lambda advantages + value targets over a flat batch with `done`
 * flags marking episode boundaries. */
export function gae(rewards: number[], values: number[], dones: boolean[], gamma: number, lambda: number): { adv: number[]; ret: number[] } {
  const n = rewards.length;
  const adv = new Array<number>(n).fill(0);
  let g = 0;
  for (let t = n - 1; t >= 0; t--) {
    const nextV = t + 1 < n ? values[t + 1] : 0;
    const nonterm = dones[t] ? 0 : 1;
    const delta = rewards[t] + gamma * nextV * nonterm - values[t];
    g = delta + gamma * lambda * nonterm * g;
    adv[t] = g;
  }
  const ret = adv.map((a, i) => a + values[i]);
  return { adv, ret };
}

// -------------------------------------------------------------------- ppo

export interface PpoConfig {
  lr: number;
  clip: number;
  entCoef: number;
  vfCoef: number;
  gamma: number;
  lambda: number;
  epochs: number;
  minibatch: number;
  maxGradNorm: number;
  maxEpSteps: number;
}

export const defaultPpoConfig: PpoConfig = {
  lr: 3e-4,
  clip: 0.2,
  entCoef: 0.01,
  vfCoef: 0.5,
  gamma: 0.99,
  lambda: 0.95,
  epochs: 3,
  minibatch: 64,
  maxGradNorm: 0.5,
  maxEpSteps: 20000,
};

/** Per-iteration statistics (the training curves the UI plots). */
export interface IterStat {
  iteration: number;
  meanReturn: number;
  stdReturn: number;
  meanEntropy: number;
  clipFrac: number;
  meanAdv: number;
}

/** One transition of the rollout. */
export interface Sample {
  obs: number[];
  action: number;
  logp: number;
  value: number;
  reward: number;
  done: boolean;
}

export interface Rollout {
  samples: Sample[];
  returns: number[];
  entropies: number[];
}

/** Minimal gym-style env contract the trainer needs. */
export interface Env {
  obsDim(): number;
  nActions(): number;
  reset(rng: Rng): number[];
  step(action: number, rng: Rng): { obs: number[]; reward: number; done: boolean };
}

/** The PPO trainer — one iteration at a time so the UI can chunk training
 * between frames without blocking the terminal. */
export class PpoTrainer {
  opt: Adam;

  constructor(public ac: ActorCritic, public cfg: PpoConfig) {
    this.opt = new Adam(cfg.lr);
  }

  /** Collect `episodes` trajectories with the current policy. */
  rollout(env: Env, rng: Rng, episodes: number): Rollout {
    const samples: Sample[] = [];
    const returns: number[] = [];
    const entropies: number[] = [];
    for (let ep = 0; ep < episodes; ep++) {
      let obs = env.reset(rng);
      let epRet = 0;
      let steps = 0;
      for (;;) {
        const f = this.ac.forward(obs);
        entropies.push(f.entropy);
        const action = this.ac.sample(rng);
        const logp = Math.log(Math.max(f.probs[action], 1e-12));
        const { obs: nobs, reward, done } = env.step(action, rng);
        samples.push({ obs, action, logp, value: f.value, reward, done });
        epRet += reward;
        obs = nobs;
        steps++;
        if (done || steps >= this.cfg.maxEpSteps) break;
      }
      returns.push(epRet);
    }
    return { samples, returns, entropies };
  }

  /** PPO-clip update over a rollout (GAE + adv normalization + epochs of
   * shuffled minibatches). Returns the clip fraction. */
  update(rng: Rng, r: Rollout): number {
    const { samples } = r;
    const rewards = samples.map((s) => s.reward);
    const values = samples.map((s) => s.value);
    const dones = samples.map((s) => s.done);
    const { adv, ret } = gae(rewards, values, dones, this.cfg.gamma, this.cfg.lambda);
    // batch-level advantage normalization
    const n = adv.length;
    if (!n) return 0;
    const mean = adv.reduce((a, b) => a + b, 0) / n;
    const std = Math.sqrt(adv.reduce((a, x) => a + (x - mean) * (x - mean), 0) / n) || 1e-8;
    for (let i = 0; i < n; i++) adv[i] = (adv[i] - mean) / std;

    const layers = this.ac.layers();
    let clipEvents = 0;
    let fwdCount = 0;
    for (let e = 0; e < this.cfg.epochs; e++) {
      const order = Array.from({ length: n }, (_, i) => i);
      for (let i = n - 1; i > 0; i--) {
        const j = Math.floor(rng.uniform() * (i + 1));
        [order[i], order[j]] = [order[j], order[i]];
      }
      for (let start = 0; start < n; start += this.cfg.minibatch) {
        const chunk = order.slice(start, start + this.cfg.minibatch);
        if (!chunk.length) break;
        this.ac.zeroGrads();
        let clipHits = 0;
        for (const i of chunk) {
          const s = samples[i];
          this.ac.forward(s.obs);
          const [c] = this.ac.backwardPpo(s.action, s.logp, adv[i], ret[i], this.cfg.clip, this.cfg.entCoef, this.cfg.vfCoef);
          clipHits += c;
        }
        clipEvents += clipHits;
        fwdCount += chunk.length;
        const k = 1 / chunk.length;
        this.ac.scaleGrads(k);
        this.opt.step(layers, this.cfg.maxGradNorm);
      }
    }
    return fwdCount ? clipEvents / fwdCount : 0;
  }

  /** One full iteration: rollout + update + stats. */
  trainIteration(env: Env, rng: Rng, iteration: number, episodesPerIter: number): IterStat {
    const r = this.rollout(env, rng, episodesPerIter);
    const clipFrac = this.update(rng, r);
    const { returns, entropies, samples } = r;
    const meanR = returns.length ? returns.reduce((a, b) => a + b, 0) / returns.length : 0;
    const stdR = returns.length ? Math.sqrt(returns.reduce((a, x) => a + (x - meanR) * (x - meanR), 0) / returns.length) : 0;
    // recompute normalized-adv mean for the stat line
    const rewards = samples.map((s) => s.reward);
    const values = samples.map((s) => s.value);
    const dones = samples.map((s) => s.done);
    const { adv } = gae(rewards, values, dones, this.cfg.gamma, this.cfg.lambda);
    const meanAdv = adv.length ? adv.reduce((a, b) => a + b, 0) / adv.length : 0;
    return {
      iteration,
      meanReturn: meanR,
      stdReturn: stdR,
      meanEntropy: entropies.length ? entropies.reduce((a, b) => a + b, 0) / entropies.length : 0,
      clipFrac,
      meanAdv,
    };
  }
}
