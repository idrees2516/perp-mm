// Headless engine debug run: print equity components over time.
import { MarketMaker } from "../src/lib/engine/engine";

const mm = new MarketMaker(12345);
const t0 = performance.now();
for (let i = 0; i < 600; i++) {
  mm.step(1.0);
  if (i % 100 === 0 || i === 599) {
    const s = mm.snapshot();
    console.log(
      `step ${i} | spot ${s.spot.toFixed(2)} | venueEq ${mm.venue.equity.toFixed(2)} (cash ${mm.venue.cash.toFixed(2)}, pos ${mm.venue.position}) | optCash ${mm.options.cash.toFixed(2)} | optMark ${s.options.net.mark.toFixed(2)} | TOTAL ${s.equity.toFixed(2)} | fills ${s.options.fills} | hedges ${s.options.hedgeLotsTotal} | vega ${s.options.net.vega.toFixed(1)}`,
    );
  }
}
console.log(`elapsed ${(performance.now() - t0).toFixed(0)}ms for 600 steps`);
