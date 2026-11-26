// Instrument the first N steps: dump every perp fill + hedge.
import { MarketMaker } from "../src/lib/engine/engine";

const mm = new MarketMaker(12345);
for (let i = 0; i < 6; i++) {
  const before = { cash: mm.venue.cash, pos: mm.venue.position };
  // capture quotes
  const q = mm.perpQuotes(1, mm.estSigma());
  mm.step(1.0);
  console.log(
    `step ${i}: mid ${mm.venue.mid.toFixed(2)} quotes bid=[${q.bid.map((l) => `${l.p.toFixed(1)}x${l.sz}`).join(",")}] ask=[${q.ask.map((l) => `${l.p.toFixed(1)}x${l.sz}`).join(",")}] cash ${before.cash.toFixed(1)}→${mm.venue.cash.toFixed(1)} pos ${before.pos}→${mm.venue.position} tape=${mm.venue.tape.length}`,
  );
}
