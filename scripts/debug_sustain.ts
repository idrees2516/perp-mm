import { MarketMaker } from "../src/lib/engine/engine";
// sustainability: 5000 steps, count halts and auto-resumes
const mm = new MarketMaker(777);
let halts = 0;
let haltedSteps = 0;
for (let i = 0; i < 5000; i++) {
  const wasHalted = mm.halted;
  mm.step(1.0);
  if (mm.halted && !wasHalted) { halts++; console.log(`halt #${halts} at step ${i}: ${mm.haltReason}`); }
  if (mm.halted) haltedSteps++;
}
const s = mm.snapshot();
console.log(`\n5000 steps: ${halts} halts (${(haltedSteps / 50).toFixed(1)}% time halted), equity ${s.equity.toFixed(0)}, fills ${s.options.fills}, cu ${s.perf.cu}`);
