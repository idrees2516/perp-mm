// Laya-guided RL — the System-1 decision model wired into the browser
// PPO loop (port of crates/rl/src/guided.rs).
//
// 1. State augmentation — the policy observation grows by the 7
//    System-1 features (4 regime probabilities, widen gate, toxicity
//    score, inventory pressure): the policy sees what the veteran
//    System-1 sees, pre-compressed to calibrated probabilities.
// 2. Prior agreement shaping — the reward gains `β·conf·1[a=suggested]`
//    (implemented as a disagreement penalty): contradicting a
//    confident System-1 costs, unless outcomes prove it wrong.
// 3. Outcome distillation — every realized transition distills its
//    hindsight labels back into the Laya heads while training: the
//    System-1 model keeps sharpening alongside the policy.
//
// The class implements the same Env contract as TuneEnv, so the stock
// PpoTrainer trains on it unchanged.

import type { Env } from "./ppo";
import { TuneEnv, type EpisodeStats } from "./tuneEnv";
import { Rng } from "@/lib/engine/math";
import type { TuningScalars } from "@/lib/engine/engine";
import { MarketAdvisor, marketFromObs, type AdvisorOut, type MarketState } from "@/lib/laya/layaCore";

const VENUE = "sim-deribit";
const SYM = "BTC-PERP";

export interface GuidedCfg {
  /** Weight on the prior-agreement term (0 = pure PPO baseline). */
  beta: number;
  /** Distill realized transitions into the Laya heads while training. */
  distill: boolean;
  /** Seed for the advisor's initial weights. */
  seed: bigint;
}

export const defaultGuidedCfg: GuidedCfg = { beta: 0.15, distill: true, seed: 20261122n };

export interface GuidedStats {
  steps: number;
  disagreements: number;
  distillLossEma: number;
  priorAgreeEma: number;
}

export function guidedDisagreementRate(s: GuidedStats): number {
  return s.steps === 0 ? 0 : s.disagreements / s.steps;
}

/** The Laya-guided wrapper: TuneEnv (8-dim) → 15-dim System-1-informed env. */
export class LayaGuidedEnv implements Env {
  advisor: MarketAdvisor;
  /** Guidance knobs (β / distill) — live-adjustable. */
  gcfg: GuidedCfg;
  /** Guidance diagnostics (disagreement rate, distill loss EMA). */
  guidedStats: GuidedStats = { steps: 0, disagreements: 0, distillLossEma: 0, priorAgreeEma: 0 };
  private last: { state: MarketState; out: AdvisorOut } | null = null;

  constructor(public inner: TuneEnv, gcfg: GuidedCfg = { ...defaultGuidedCfg }) {
    this.gcfg = gcfg;
    this.advisor = new MarketAdvisor(gcfg.seed);
  }

  obsDim(): number {
    return this.inner.obsDim() + 7;
  }

  nActions(): number {
    return this.inner.nActions();
  }

  private freshDecision(obs: number[]) {
    const state = marketFromObs(obs, VENUE, SYM);
    const out = this.advisor.decide(state);
    this.last = { state, out };
  }

  private extend(obs: number[]): number[] {
    const o = obs.slice();
    if (this.last) {
      const { out } = this.last;
      o.push(...out.regimeProbs, out.widenP, out.toxicity, out.invPressure);
    } else {
      o.push(0.25, 0.25, 0.25, 0.25, 0.5, 0, 0);
    }
    return o;
  }

  /** The standing System-1 decision for the current observation. */
  current(): AdvisorOut | null {
    return this.last?.out ?? null;
  }

  reset(rng: Rng): number[] {
    const obs = this.inner.reset(rng);
    this.freshDecision(obs);
    return this.extend(obs);
  }

  step(action: number, rng: Rng): { obs: number[]; reward: number; done: boolean } {
    const { obs: nobs, reward: r0, done } = this.inner.step(action, rng);
    const { state, out } = this.last ?? {
      state: marketFromObs(nobs, VENUE, SYM),
      out: this.advisor.decide(marketFromObs(nobs, VENUE, SYM)),
    };
    // prior agreement shaping
    let r = r0;
    if (action !== out.action && this.gcfg.beta > 0) {
      r -= this.gcfg.beta * out.actionConf;
      this.guidedStats.disagreements++;
    }
    const pTaken = out.actionProbs[action] ?? 0;
    this.guidedStats.steps++;
    this.guidedStats.priorAgreeEma += (Math.log(Math.max(pTaken, 1e-9)) - this.guidedStats.priorAgreeEma) * 0.01;
    // outcome distillation (the feedback loop)
    if (this.gcfg.distill) {
      const next = marketFromObs(nobs, VENUE, SYM);
      const l = this.advisor.learnFromTransition(state, next, action, r0);
      this.guidedStats.distillLossEma += (l - this.guidedStats.distillLossEma) * 0.02;
    }
    this.freshDecision(nobs);
    return { obs: this.extend(nobs), reward: r, done };
  }

  // ---- TuneEnv-compat surface (for panels that read the inner env) ----

  /** The inner env's config (episodeSteps, decisionEvery, …) — panels
   * treat a guided env and a plain TuneEnv interchangeably. */
  get cfg() {
    return this.inner.cfg;
  }

  tuning(): TuningScalars {
    return this.inner.tuning();
  }

  /** Greedy episodes THROUGH the guided env (System-1 live; shaping off
   * at eval — the policy is what's graded). Same contract as
   * TuneEnv.runGreedyEpisode so panels can call either. */
  runGreedyEpisode(acForward: (obs: number[]) => { probs: number[] }, seed: number): EpisodeStats {
    // β=0 during eval: grade the policy, not the shaping
    const savedBeta = this.gcfg.beta;
    const savedDistill = this.gcfg.distill;
    this.gcfg.beta = 0;
    this.gcfg.distill = false;
    try {
      const rng = new Rng(99173n);
      let obs = this.reset(rng);
      for (;;) {
        const f = acForward(obs);
        let best = 0;
        for (let i = 1; i < f.probs.length; i++) if (f.probs[i] > f.probs[best]) best = i;
        const res = this.step(best, rng);
        obs = res.obs;
        if (res.done) break;
      }
      return this.inner.stats();
    } finally {
      this.gcfg.beta = savedBeta;
      this.gcfg.distill = savedDistill;
    }
  }

  /** Neutral-policy episode (baseline comparison) through the inner env. */
  runNeutralEpisode(seed: number): EpisodeStats {
    return this.inner.runNeutralEpisode(seed);
  }

  stats(): EpisodeStats {
    return this.inner.stats();
  }
}
