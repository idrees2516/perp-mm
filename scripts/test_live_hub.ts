// Headless validation of the live venue hub: poll every venue, check
// quantities/IVs/ages, prove quantities actually CHANGE between polls
// (the staleness fix), and cross-check OKX's inverted IVs vs Deribit.

import { getHub } from "../src/lib/live/hub";
import type { LiveMarketSnapshot } from "../src/lib/live/types";

function venueRows(s: LiveMarketSnapshot) {
  return s.venues.map((v) => ({
    id: v.id,
    ok: v.ok,
    fails: v.fails,
    pollMs: v.pollMs,
    index: v.index,
    chain: v.chain.map((e) => `${e.label}(${e.options.length}/${e.atmIv.toFixed(3)})`),
    ivSpreadPts: v.stats.medianIvSpreadPts.toFixed(2),
    twoSided: v.stats.twoSided,
    topDepth: v.stats.medianTopDepth.toFixed(3),
    oi: Math.round(v.stats.totalOi),
    vol24h: Math.round(v.stats.totalVol24h),
    tradesPerHour: v.stats.tradesPerHour.toFixed(1),
    perp: v.perp ? `${v.perp.bid}/${v.perp.ask} sz ${v.perp.bidSz.toFixed(2)}/${v.perp.askSz.toFixed(2)} fund ${v.perp.fundingRate.toFixed(6)}${v.perp.fundingEst ? "(est)" : ""}` : "—",
    note: (v.note ?? "").slice(0, 90),
  }));
}

function qDigest(s: LiveMarketSnapshot) {
  // quantity fingerprint of the first two venues' nearest expiry
  const out: Record<string, string> = {};
  for (const v of s.venues) {
    const e = v.chain[0];
    if (!e) continue;
    out[v.id] = e.options
      .filter((o) => o.bidSz > 0)
      .slice(0, 6)
      .map((o) => `${o.sym.split("-").slice(-3).join("-")}:${o.bidSz.toFixed(2)}/${o.askSz.toFixed(2)}`)
      .join(" ");
  }
  return out;
}

async function main() {
  const hub = getHub();
  console.log("polling venues (waiting for all five)…");
  const t0 = Date.now();
  let s1 = hub.waitForFirst(15000) ? await hub.waitForFirst(15000) : hub.snapshot();
  // wait until every polled venue has a first snapshot (or 50s)
  while (Date.now() - t0 < 50000) {
    s1 = hub.snapshot();
    const need = ["deribit", "bybit", "okx", "binance", "paradex"].filter((id) => !s1.venues.find((v) => v.id === id));
    if (!need.length) break;
    await new Promise((r) => setTimeout(r, 500));
  }
  console.log(`all venues after ${Date.now() - t0}ms`);
  console.table(venueRows(s1));

  let fails = 0;
  const check = (name: string, cond: boolean, extra = "") => {
    console.log(`${cond ? "PASS" : "FAIL"}  ${name}${extra ? "  — " + extra : ""}`);
    if (!cond) fails++;
  };

  const deribit = s1.venues.find((v) => v.id === "deribit");
  const bybit = s1.venues.find((v) => v.id === "bybit");
  const okx = s1.venues.find((v) => v.id === "okx");
  const binance = s1.venues.find((v) => v.id === "binance");
  const paradex = s1.venues.find((v) => v.id === "paradex");

  check("deribit ok", !!deribit?.ok, deribit?.err ?? "");
  check("deribit chain ≥ 3 expiries", (deribit?.chain.length ?? 0) >= 3);
  check("deribit real sizes present", (deribit?.chain[0]?.options.filter((o) => o.bidSz > 0).length ?? 0) >= 6);
  check("deribit perp book ≥ 8 levels", (deribit?.perp?.book.bids.length ?? 0) >= 8);
  check("deribit IV spread in (0, 20] vol pts", deribit!.stats.medianIvSpreadPts > 0 && deribit!.stats.medianIvSpreadPts <= 20, `${deribit?.stats.medianIvSpreadPts.toFixed(2)}`);

  check("bybit ok", !!bybit?.ok, bybit?.err ?? "");
  check("bybit sizes present", (bybit?.chain[0]?.options.filter((o) => o.bidSz > 0).length ?? 0) >= 8);
  check("bybit funding real", bybit?.perp?.fundingEst === false);

  check("okx ok", !!okx?.ok, okx?.err ?? "");
  check("okx IVs inverted (nearest ATM in 20..80%)", (() => {
    const e = okx?.chain[0];
    const atm = e?.options.filter((o) => Math.abs(o.strike / (okx?.index ?? 1) - 1) < 0.03 && o.ivMark > 0);
    return !!atm?.length && atm.every((o) => o.ivMark > 0.2 && o.ivMark < 0.8);
  })());

  check("binance ok", !!binance?.ok, binance?.err ?? "");
  check("binance depth-enriched rows ≥ 8", (binance?.chain[0]?.options.filter((o) => o.enriched && o.bidSz > 0).length ?? 0) >= 8);

  check("paradex ok (listed, may be sparse)", !!paradex?.ok, paradex?.note?.slice(0, 60) ?? "");

  // cross-venue ATM IV agreement (OKX inversion sanity + real arb view)
  const atm = (v?: typeof deribit) => {
    if (!v || !v.chain[0]) return 0;
    const s = v.index;
    const rows = v.chain[0].options.filter((o) => Math.abs(o.strike / s - 1) < 0.025 && o.ivMark > 0.15);
    return rows.length ? rows.reduce((a, o) => a + o.ivMark, 0) / rows.length : 0;
  };
  const ivs = { deribit: atm(deribit), bybit: atm(bybit), okx: atm(okx), binance: atm(binance) };
  console.log("nearest-expiry ATM IVs:", Object.fromEntries(Object.entries(ivs).map(([k, v]) => [k, (v * 100).toFixed(2) + "%"])));
  const vals = Object.values(ivs).filter((v) => v > 0);
  if (vals.length >= 2) {
    const spread = Math.max(...vals) - Math.min(...vals);
    check("cross-venue ATM IV agreement ≤ 5 vol pts", spread <= 0.05, `spread ${(spread * 100).toFixed(2)} pts`);
  }

  // staleness fix: wait for the next poll cycle and prove quantities move
  console.log("waiting 6.5s for the next poll cycle…");
  await new Promise((r) => setTimeout(r, 6500));
  const s2 = hub.snapshot();
  const d1 = qDigest(s1);
  const d2 = qDigest(s2);
  let changed = 0;
  for (const k of Object.keys(d1)) {
    if (d1[k] !== d2[k]) changed++;
    console.log(`[${k}] poll1: ${d1[k].slice(0, 110) || "(empty)"}`);
    console.log(`[${k}] poll2: ${d2[k].slice(0, 110) || "(empty)"}`);
  }
  check("quantities refresh across polls (staleness fix)", changed >= 2, `${changed}/${Object.keys(d1).length} venues changed`);

  // ages advance / timestamps sane
  const now = s2.serverNow;
  for (const v of s2.venues) {
    if (!v.ok || !v.lastOkMs) continue;
    const age = now - v.lastOkMs;
    check(`${v.id} age < 12s`, age < 12000, `${(age / 1000).toFixed(1)}s`);
  }

  console.log(fails === 0 ? "\nALL LIVE-HUB CHECKS PASSED" : `\n${fails} CHECKS FAILED`);
  process.exit(fails === 0 ? 0 : 1);
}

main().catch((e) => {
  console.error("fatal:", e);
  process.exit(1);
});
