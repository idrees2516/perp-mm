// Check halt reason + risk state evolution.
import { MarketMaker } from "../src/lib/engine/engine";

const mm = new MarketMaker(12345);
for (let i = 0; i < 600; i++) {
  mm.step(1.0);
  if (mm.halted && i < 300) {
    console.log(`HALTED at step ${i}: ${mm.haltReason}`);
    console.log(`  equity ${mm.totalEquity().toFixed(1)} peak ${(mm as unknown as { peakEquity: number }).peakEquity.toFixed(1)} pos ${mm.venue.position} vega ${mm.optNet.vega.toFixed(1)}`);
    break;
  }
  if (i % 50 === 0) {
    const peak = (mm as unknown as { peakEquity: number }).peakEquity;
    console.log(`step ${i}: eq ${mm.totalEquity().toFixed(1)} peak ${peak.toFixed(1)} dd ${(peak - mm.totalEquity()).toFixed(1)} pos ${mm.venue.position} vega ${mm.optNet.vega.toFixed(1)} optFills ${mm.options.fills}`);
  }
}
