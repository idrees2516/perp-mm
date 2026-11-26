// Dynamic quote sizing — the TS mirror of the Rust `engine::sizing`
// module. How many lots to display at each price level: the size
// breathes with volatility (AS per-lot risk gamma*sigma^2/2 -> size
// ~ 1/sigma^2), inventory (fade the adding side, lean the unwind side),
// per-side toxicity (Albers et al. 2025: smaller AND wider on the toxic
// side), funding carry (Le 2025: the paying side is haircut), margin
// utilization (SFPM: linear throttle on new risk), queue crowding at
// the touch, and ladder depth (geometric growth). Rounded to venue lot
// conventions.

/** Tunable desk policy for the dynamic sizer. */
export interface SizePolicy {
  /** Desk base size in lots at reference conditions. */
  baseLots: number;
  /** FIXED desk reference sigma (price units per sqrt(second)) — the
   *  vol the desk sized `baseLots` for. NOT the process sigma: when
   *  realized vol doubles against the desk's risk appetite, size must
   *  shrink regardless of what the simulator's process is. */
  sigmaRefPerSec: number;
  /** Clamp for the volatility scalar (both ends). */
  volClamp: [number, number];
  /** Taper strength of the adding side (fraction of qTaper). */
  taperStrength: number;
  /** Floor for the adding side's inventory scalar. */
  taperFloor: number;
  /** Boost ceiling for the unwind side's inventory scalar. */
  unwindBoost: number;
  /** Exponent of the toxicity size response (1 / mult^nu). */
  toxExp: number;
  /** Floor for the toxicity scalar. */
  toxFloor: number;
  /** Size haircut per unit of adverse expected-funding fraction. */
  carryWeight: number;
  /** Floor for the carry scalar. */
  carryFloor: number;
  /** Margin utilization with full size / fully throttled. */
  utilRef: number;
  utilHard: number;
  /** Floor for the margin scalar (unwind depth stays alive). */
  marginFloor: number;
  /** Queue reference in lots (queue ahead == this halves size).
   *  Calibrated to the venue's typical touch size (~40 resting lots):
   *  the scalar measures crowding RELATIVE to normal. */
  queueRef: number;
  /** Floor for the queue scalar. */
  queueFloor: number;
  /** Geometric ladder growth per level index. */
  depthGrowth: number;
  /** Venue lot conventions. */
  lotStep: number;
  minLots: number;
  maxLots: number;
}

export const DEFAULT_SIZE_POLICY: SizePolicy = {
  baseLots: 5,
  sigmaRefPerSec: 0.02,
  volClamp: [0.25, 4],
  taperStrength: 0.8,
  taperFloor: 0.15,
  unwindBoost: 2.5,
  toxExp: 0.7,
  toxFloor: 0.2,
  carryWeight: 400,
  carryFloor: 0.3,
  utilRef: 0.5,
  utilHard: 0.9,
  marginFloor: 0.1,
  queueRef: 20,
  queueFloor: 0.25,
  depthGrowth: 0.5,
  lotStep: 1,
  minLots: 1,
  maxLots: 50,
};

/** Live state feeding the sizer (one snapshot per requote). */
export interface SizeInputs {
  /** Horizon-scaled sigma actually used for quoting (price units). */
  sigmaH: number;
  /** Horizon-scaled desk reference sigma. */
  sigmaRef: number;
  /** Unhedged combined inventory (signed lots; + long). */
  q: number;
  /** Inventory scale at which the taper saturates (lots). */
  qTaper: number;
  /** Toxicity spread multiplier on the bid side (1 = clean). */
  toxBid: number;
  /** Toxicity spread multiplier on the ask side (1 = clean). */
  toxAsk: number;
  /** Signed funding rate per interval (longs pay when > 0). */
  fundingRate: number;
  /** Funding interval (seconds). */
  fundingInterval: number;
  /** Quoting horizon (seconds). */
  horizon: number;
  /** Portfolio-margin utilization in [0, 1]. */
  marginUtil: number;
  /** Queue ahead at the touch join level (lots). */
  queueAhead: number;
}

/** Per-side multiplier decomposition (UI observability). */
export interface SizeBreakdown {
  vol: number;
  inventory: number;
  toxicity: number;
  carry: number;
  margin: number;
  queue: number;
  depth: number;
  /** Final displayed lots (pre-rounding). */
  raw: number;
  /** Final displayed lots (venue-convention rounded). */
  lots: number;
}

export type SizeSide = "bid" | "ask";

const clampf = (x: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, x));

/** Volatility scalar: equal risk budget per quote -> size ~ 1/sigmaH^2. */
export function volScalar(sigmaH: number, sigmaRef: number, clampRange: [number, number]): number {
  const s = Math.max(Math.abs(sigmaH), 1e-9);
  const r = Math.max(Math.abs(sigmaRef), 1e-9);
  return clampf((r / s) * (r / s), clampRange[0], clampRange[1]);
}

/** Inventory scalar: the adding side tapers, the unwind side leans in
 *  (AS reservation skew / GLFT ladder taper). */
export function inventoryScalar(
  q: number,
  qTaper: number,
  side: SizeSide,
  pol: SizePolicy,
): number {
  const scale = Math.max(qTaper, 1);
  const x = clampf(Math.abs(q) / scale, 0, 1.5);
  const sign = side === "bid" ? 1 : -1;
  const adding = sign * q > 0;
  return adding
    ? clampf(1 - pol.taperStrength * x, pol.taperFloor, 1)
    : clampf(1 + x, 1, pol.unwindBoost);
}

/** Toxicity scalar (Albers 2025): 1 / mult^nu on the toxic side. */
export function toxicityScalar(mult: number, pol: SizePolicy): number {
  const m = Math.max(mult, 1);
  return clampf(Math.pow(m, -pol.toxExp), pol.toxFloor, 1);
}

/** Funding-carry scalar (Le 2025): haircut the side whose post-fill
 *  position pays the funding over the quoting horizon. */
export function carryScalar(
  side: SizeSide,
  fundingRate: number,
  fundingInterval: number,
  horizon: number,
  pol: SizePolicy,
): number {
  const interval = Math.max(fundingInterval, 1);
  const frac = fundingRate * clampf(horizon / interval, 0, 1);
  const sign = side === "bid" ? 1 : -1;
  const adverse = sign * fundingRate > 0;
  return adverse
    ? clampf(1 - pol.carryWeight * Math.abs(frac), pol.carryFloor, 1)
    : 1;
}

/** Margin scalar: linear throttle between utilRef and utilHard. */
export function marginScalar(util: number, pol: SizePolicy): number {
  const u = clampf(util, 0, 1);
  const span = Math.max(pol.utilHard - pol.utilRef, 1e-6);
  return clampf((pol.utilHard - u) / span, pol.marginFloor, 1);
}

/** Queue scalar: display shrinks with the queue ahead at the join. */
export function queueScalar(ahead: number, pol: SizePolicy): number {
  const a = Math.max(ahead, 0);
  return clampf(pol.queueRef / (pol.queueRef + a), pol.queueFloor, 1);
}

/** Round to the venue lot conventions. */
export function roundLots(raw: number, pol: SizePolicy): number {
  const step = Math.max(pol.lotStep, 1);
  const min = Math.max(pol.minLots, pol.lotStep);
  const max = pol.maxLots >= min ? pol.maxLots : min;
  const stepped = Math.round(Math.max(raw, 0) / step) * step;
  return clampf(stepped, min, max);
}

/** Full dynamic size for one side and ladder level. */
export function dynamicSize(
  inp: SizeInputs,
  pol: SizePolicy,
  side: SizeSide,
  level: number,
): { lots: number; bd: SizeBreakdown } {
  const vol = volScalar(inp.sigmaH, inp.sigmaRef, pol.volClamp);
  const inv = inventoryScalar(inp.q, inp.qTaper, side, pol);
  const tox = toxicityScalar(side === "bid" ? inp.toxBid : inp.toxAsk, pol);
  const car = carryScalar(side, inp.fundingRate, inp.fundingInterval, inp.horizon, pol);
  const mgn = marginScalar(inp.marginUtil, pol);
  const que = level === 0 ? queueScalar(inp.queueAhead, pol) : 1;
  const dep = 1 + pol.depthGrowth * level;
  const raw = pol.baseLots * vol * inv * tox * car * mgn * que * dep;
  const lots = roundLots(raw, pol);
  return {
    lots,
    bd: { vol, inventory: inv, toxicity: tox, carry: car, margin: mgn, queue: que, depth: dep, raw, lots },
  };
}
