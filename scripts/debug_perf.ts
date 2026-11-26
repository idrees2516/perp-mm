import { MarketMaker } from "../src/lib/engine/engine";
const mm = new MarketMaker(12345);
for (let i = 0; i < 50; i++) mm.step(1.0);
const s = mm.snapshot();
console.log("perf:", JSON.stringify(s.perf));
