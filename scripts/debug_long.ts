import { MarketMaker } from "../src/lib/engine/engine";
const mm = new MarketMaker(12345);
let haltedAt = -1;
for (let i = 0; i < 5000; i++) {
  mm.step(1.0);
  if (mm.halted && haltedAt < 0) { haltedAt = i; console.log(`halted at ${i}: ${mm.haltReason}`); break; }
}
const s = mm.snapshot();
console.log(`steps ${mm.steps} halted=${mm.halted} cu=${s.perf.cu} ops=${s.perf.ops} fills=${s.options.fills} equity=${s.equity.toFixed(1)}`);
