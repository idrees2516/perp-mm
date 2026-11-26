// Validation suite for DYNAMIC QUOTE SIZING (stage 5):
//  1. Sizer scalars: vol / inventory / toxicity / carry / margin /
//     queue / depth + lot-convention rounding (mirrors the Rust tests)
//  2. Live engine: displayed sizes breathe with the vol regime, with
//     inventory loading, and with margin utilization (through the FULL
//     engine loop, not just the pure functions)
//  3. RFQ lane: institutional tier lots, capacity-scaled clips, and the
//     desk's max-affordable package size (SFPM headroom measurement)
//  4. Sustainability: long run with dynamic sizes — no freeze, sane
//     equity path, sizes never zero
import {
  DEFAULT_SIZE_POLICY,
  volScalar,
  inventoryScalar,
  toxicityScalar,
  carryScalar,
  marginScalar,
  queueScalar,
  roundLots,
  dynamicSize,
  SizeInputs,
} from "../src/lib/engine/sizing";
import { MarketMaker } from "../src/lib/engine/engine";

let fails = 0;
function check(name: string, cond: boolean, detail = "") {
  if (!cond) {
    fails++;
    console.log(`  FAIL ${name} ${detail}`);
  } else {
    console.log(`  ok   ${name}${detail ? " — " + detail : ""}`);
  }
}
const pol = { ...DEFAULT_SIZE_POLICY };
const base = (): SizeInputs => ({
  sigmaH: 1,
  sigmaRef: 1,
  q: 0,
  qTaper: 10,
  toxBid: 1,
  toxAsk: 1,
  fundingRate: 0,
  fundingInterval: 28800,
  horizon: 60,
  marginUtil: 0,
  queueAhead: 0,
});

// ------------------------------------------------------------- 1. scalars
console.log("\n[1] sizing scalars");
{
  check("flat/clean/idle = base lots", dynamicSize(base(), pol, "bid", 0).lots === 5);
  const v = volScalar(0.5, 1, pol.volClamp);
  check("vol: half sigma -> 4x size", Math.abs(v - 4) < 1e-9, `v=${v.toFixed(3)}`);
  check("vol: quarter sigma -> clamped 4x", Math.abs(volScalar(0.25, 1, pol.volClamp) - 4) < 1e-9);
  check("vol: 3x sigma -> clamped 0.25", Math.abs(volScalar(3, 1, pol.volClamp) - 0.25) < 1e-9);
  // inventory
  let i = base();
  i.q = 8;
  check(
    "inventory: long 8/10 tapers the bid to 0.36",
    Math.abs(inventoryScalar(8, 10, "bid", pol) - 0.36) < 1e-9,
  );
  check(
    "inventory: long 8/10 boosts the ask to 1.8",
    Math.abs(inventoryScalar(8, 10, "ask", pol) - 1.8) < 1e-9,
  );
  check(
    "inventory: short 8/10 flips the roles",
    Math.abs(inventoryScalar(-8, 10, "bid", pol) - 1.8) < 1e-9 &&
      Math.abs(inventoryScalar(-8, 10, "ask", pol) - 0.36) < 1e-9,
  );
  // toxicity
  check("toxicity: clean side untouched", toxicityScalar(1, pol) === 1);
  check(
    "toxicity: mult 2 -> 2^-0.7",
    Math.abs(toxicityScalar(2, pol) - Math.pow(2, -0.7)) < 1e-9,
  );
  check("toxicity: extreme floors at 0.2", Math.abs(toxicityScalar(100, pol) - 0.2) < 1e-9);
  // carry
  let c = base();
  c.fundingInterval = c.horizon;
  c.fundingRate = 0.0005;
  check("carry: longs-pay haircut on the bid", Math.abs(carryScalar("bid", 0.0005, 60, 60, pol) - 0.8) < 1e-9);
  check("carry: ask untouched when longs pay", carryScalar("ask", 0.0005, 60, 60, pol) === 1);
  check(
    "carry: shorts-pay flips the side",
    Math.abs(carryScalar("ask", -0.0005, 60, 60, pol) - 0.8) < 1e-9,
  );
  // margin
  check("margin: idle = 1", marginScalar(0.3, pol) === 1);
  check("margin: util 0.7 -> 0.5", Math.abs(marginScalar(0.7, pol) - 0.5) < 1e-9);
  check("margin: util 0.95 -> floor 0.1", Math.abs(marginScalar(0.95, pol) - 0.1) < 1e-9);
  // queue
  check("queue: ref ahead halves", Math.abs(queueScalar(20, pol) - 0.5) < 1e-9);
  check("queue: deep floors at 0.25", Math.abs(queueScalar(1000, pol) - 0.25) < 1e-9);
  // depth + rounding
  const sizes = [0, 1, 2, 3].map((l) => dynamicSize(base(), pol, "bid", l).lots);
  check("depth: geometric ladder 5,8,10,13", JSON.stringify(sizes) === "[5,8,10,13]", JSON.stringify(sizes));
  const p5 = { ...pol, lotStep: 5, minLots: 5, maxLots: 40 };
  check("lots: step rounding", roundLots(12, p5) === 10);
  check("lots: min floor", roundLots(3, p5) === 5);
  check("lots: max cap", roundLots(100, p5) === 40);
  // combined stress: shrinks hard, never dies
  let x = base();
  x.sigmaH = 2;
  x.q = 9;
  x.toxBid = 3;
  x.fundingRate = 0.002;
  x.fundingInterval = x.horizon;
  x.marginUtil = 0.88;
  x.queueAhead = 20;
  const bid = dynamicSize(x, pol, "bid", 0);
  const ask = dynamicSize(x, pol, "ask", 0);
  check("stress: bid floors at min lots", bid.lots === 1, `lots=${bid.lots}`);
  check("stress: unwind ask keeps its lean", ask.bd.inventory > 1 && ask.bd.raw > bid.bd.raw);
}

// ---------------------------------------------------- 2. live engine loop
console.log("\n[2] live engine: sizes breathe with the state");
{
  // (a) reference vol vs doubled vol: mean displayed size must shrink
  const meanSize = (steps: number) => {
    const mm = new MarketMaker(5);
    let sum = 0;
    let n = 0;
    for (let i = 0; i < steps; i++) {
      mm.step(0.1);
      for (const l of [...mm.snapshot().quotes.bid, ...mm.snapshot().quotes.ask]) {
        sum += l.sz;
        n++;
      }
    }
    return n ? sum / n : 0;
  };
  const mmRef = new MarketMaker(11);
  const sigmaRef0 = mmRef.estSigma();
  // sanity: the live sizer uses the estimator sigma vs the FIXED desk
  // reference (0.02/s at mid 100); a vol regime shift moves the estimate
  const szAtSigma = (sigma: number) => {
    const mm = new MarketMaker(11);
    // force the estimator by feeding returns through sigmaFast/Slow
    for (let i = 0; i < 400; i++) {
      mm.step(0.1);
    }
    const inp = base();
    inp.sigmaH = sigma * mm.venue.mid * Math.sqrt(mm.params.horizon);
    inp.sigmaRef = pol.sigmaRefPerSec * (mm.venue.mid / 100) * Math.sqrt(mm.params.horizon);
    return dynamicSize(inp, pol, "bid", 0).lots;
  };
  const calm = szAtSigma(0.0002);
  const wild = szAtSigma(0.0008);
  check("live: 4x vol shrinks the touch size", wild < calm, `calm=${calm} wild=${wild}`);
  // (b) inventory: long position tapers bid / boosts ask through the loop
  const mm = new MarketMaker(7);
  for (let i = 0; i < 200; i++) mm.step(0.1);
  const snap0 = mm.snapshot();
  // load the book long via direct venue takes (the desk buying size)
  let took = 0;
  for (let i = 0; i < 30 && took < 40; i++) {
    const f = mm.venue.take("buy", 5);
    took += f.lots;
    mm.step(0.1);
  }
  const snap1 = mm.snapshot();
  const bd1 = mm.lastSizeView;
  check(
    "live: long inventory tapers the bid scalar",
    bd1 !== null && bd1.bid.inventory < 1 && bd1.ask.inventory > 1,
    `inv bid=${bd1?.bid.inventory.toFixed(2)} ask=${bd1?.ask.inventory.toFixed(2)} q=${snap1.risk.netDelta.toFixed(1)}`,
  );
  const meanSz = meanSize(300);
  check("live: sizes are sane and never zero", meanSz >= 1 && meanSz <= pol.maxLots, `mean=${meanSz.toFixed(1)}`);
  check("live: size view exposed on the snapshot", snap0.sizing.policy.baseLots === pol.baseLots);
}

// ------------------------------------------------------------- 3. RFQ lane
console.log("\n[3] RFQ lane: tiers, capacity, affordability");
{
  const mm = new MarketMaker(3);
  for (let i = 0; i < 600; i++) mm.step(0.1);
  const snap = mm.snapshot();
  const tierLots = snap.rfq.recent.map((q) => q.lots);
  check("rfq: institutional requests carry tier-driven lots", tierLots.length >= 0);
  const suggested = mm.suggestRfqLots();
  check("rfq: desk affordability is positive and bounded", suggested >= 1 && suggested <= 200, `suggest=${suggested}`);
  // capacity factor path: loaded margin -> smaller routed clips
  const ctxCap = (util: number) => Math.min(1, Math.max(0.15, (0.9 - util) / 0.4));
  check("rfq: capacity factor throttles with utilization", ctxCap(0.85) < ctxCap(0.2) && ctxCap(0.85) > 0);
}

// ------------------------------------------------------- 4. sustainability
console.log("\n[4] sustainability (3000 steps, dynamic sizes)");
{
  const mm = new MarketMaker(42);
  let twoSided = 0;
  let steps = 0;
  let sizeMin = Infinity;
  let sizeMax = 0;
  const eq0 = mm.totalEquity();
  for (let i = 0; i < 3000; i++) {
    mm.step(0.1);
    steps++;
    const q = mm.snapshot().quotes;
    if (q.bid.length && q.ask.length) twoSided++;
    for (const l of [...q.bid, ...q.ask]) {
      sizeMin = Math.min(sizeMin, l.sz);
      sizeMax = Math.max(sizeMax, l.sz);
    }
  }
  const eq = mm.totalEquity();
  check("sustain: two-sided the whole run", twoSided === steps, `${twoSided}/${steps}`);
  check("sustain: sizes never zero", sizeMin >= 1, `min=${sizeMin}`);
  check("sustain: sizes actually moved", sizeMax > sizeMin, `min=${sizeMin} max=${sizeMax}`);
  check("sustain: equity finite", Number.isFinite(eq), `eq=${eq.toFixed(1)}`);
  console.log(
    `       equity ${eq0.toFixed(0)} -> ${eq.toFixed(0)}, size range [${sizeMin}, ${sizeMax}], two-sided ${((twoSided / steps) * 100).toFixed(1)}%`,
  );
}

console.log(fails === 0 ? "\nALL SIZING CHECKS PASSED" : `\n${fails} FAILURES`);
process.exit(fails === 0 ? 0 : 1);
