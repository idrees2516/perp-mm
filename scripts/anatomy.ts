// Full anatomy of the position-limit deadlock (seed 26 — worst case).
import { MarketMaker } from "../src/lib/engine/engine";

const mm = new MarketMaker(26);
let phase: "pre" | "watch" = "pre";
let resumedAt = -1;
let halts = 0;
for (let i = 0; i < 1400; i++) {
  const wasHalted = mm.halted;
  mm.step(1.0);
  if (mm.halted && !wasHalted && phase === "pre") {
    halts++;
    console.log(`[t=${i}] halt #${halts}: ${mm.haltReason} | rawPos=${mm.venue.position} optDeltaLots=${(mm.optNet.delta).toFixed(1)} unhedged=${(mm.venue.position + mm.optNet.delta).toFixed(2)} vega=${mm.optNet.vega.toFixed(0)}`);
    if (mm.haltReason.includes("position limit") && resumedAt < 0) {
      phase = "watch";
      resumedAt = i;
      console.log("    -> resume clicked");
      mm.resume();
    }
  }
  if (phase === "watch" && i >= resumedAt && (i - resumedAt) % 60 === 0 && i - resumedAt <= 360) {
    const q = mm.snapshot().quotes;
    console.log(`[t=${i}] +${i - resumedAt}s: halted=${mm.halted ? "YES (" + mm.haltReason + ")" : "no"} bids=${q.bid.length} asks=${q.ask.length} rawPos=${mm.venue.position} unhedged=${(mm.venue.position + mm.optNet.delta).toFixed(1)}`);
    if (mm.halted) { mm.resume(); resumedAt = i; console.log("    -> resume clicked again (user retry loop)"); }
  }
}
