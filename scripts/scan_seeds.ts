// Scan seeds for the position-limit breach + resume-rehalt loop.
import { MarketMaker } from "../src/lib/engine/engine";

for (let seed = 1; seed <= 40; seed++) {
  const mm = new MarketMaker(seed);
  let posHalts = 0;
  let resumeRehalt = -1;
  let firstPosHalt = -1;
  let haltedSteps = 0;
  for (let i = 0; i < 3000; i++) {
    const wasHalted = mm.halted;
    mm.step(1.0);
    if (mm.halted) haltedSteps++;
    if (mm.halted && !wasHalted) {
      if (mm.haltReason.includes("position limit")) {
        posHalts++;
        if (firstPosHalt < 0) firstPosHalt = i;
        if (posHalts === 1) {
          // user clicks resume right away
          mm.resume();
          const t0 = i;
          // watch the next 12 steps for re-halt
          for (let j = 0; j < 12; j++) {
            mm.step(1.0);
            i++;
            if (mm.halted) { resumeRehalt = i - t0; break; }
          }
        }
      }
    }
  }
  if (posHalts > 0) {
    console.log(`seed ${seed}: posLimitHalts=${posHalts} first at t=${firstPosHalt}s, rehalt ${resumeRehalt}s after resume, ${((haltedSteps / 3000) * 100).toFixed(1)}% halted`);
  }
}
