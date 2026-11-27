// Health endpoint — the single source of truth every operational
// surface (systemd ExecStartPost, deploy/healthcheck.sh, the compose
// healthcheck, the standby promotion procedure) probes:
//
//   GET /api/health
//   {
//     ok: boolean,            // false = page someone
//     web:  { uptime_s, ts },
//     engine: {
//       state: "fresh" | "stale" | "missing",   // prod_state.json age
//       age_s, snapshot: { session, kill, recovery },
//       paper: { mode, fills, position, pnl, drill_ms, drill_pass, recon_match }
//     }
//   }
//
// Fail-honest: a missing/stale engine snapshot still answers 200 with
// ok:false + the reason — the healthcheck script (not this route)
// decides paging semantics by exit code.

import { NextResponse } from "next/server";
import { readFileSync, existsSync, statSync } from "node:fs";
import { join } from "node:path";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";

const BOOT_TS = Date.now();
const MAX_STALE_MS = 10 * 60 * 1000; // one slow capture cycle

function dataDir(): string {
  return process.env.PERP_MM_DATA ?? "/home/z/my-project/perp-mm/data";
}

function readJson(rel: string): Record<string, unknown> | null {
  const p = join(dataDir(), rel);
  if (!existsSync(p)) return null;
  try {
    return JSON.parse(readFileSync(p, "utf8")) as Record<string, unknown>;
  } catch {
    return null;
  }
}

function ageOf(rel: string): number | null {
  const p = join(dataDir(), rel);
  if (!existsSync(p)) return null;
  try {
    return (Date.now() - statSync(p).mtimeMs) / 1000;
  } catch {
    return null;
  }
}

export async function GET() {
  const prodState = readJson("prod_stack/prod_state.json");
  const paper = readJson("prod_stack/session.json");
  const stateAge = ageOf("prod_stack/prod_state.json");
  const paperAge = ageOf("prod_stack/session.json");

  const engineState =
    stateAge === null ? "missing" : stateAge * 1000 > MAX_STALE_MS ? "stale" : "fresh";

  // engine facts worth surfacing at the health layer
  const kill = (prodState?.kill ?? null) as Record<string, unknown> | null;
  const recovery = (prodState?.recovery ?? null) as Record<string, unknown> | null;
  const session = (prodState?.session ?? null) as Record<string, unknown> | null;

  const body = {
    ok: engineState === "fresh",
    web: {
      uptime_s: Math.round((Date.now() - BOOT_TS) / 1000),
      ts: new Date().toISOString(),
    },
    engine: {
      state: engineState,
      age_s: stateAge === null ? null : Math.round(stateAge),
      paper_age_s: paperAge === null ? null : Math.round(paperAge),
      snapshot: session
        ? {
            venue: session.venue,
            pair: session.pair,
            bars: session.bars,
            mode: session.mode,
          }
        : null,
      kill: kill
        ? {
            state: kill.state,
            trigger: kill.trigger ?? null,
          }
        : null,
      recovery: recovery
        ? {
            verdict: recovery.verdict,
            rto_ms: recovery.rto_ms,
            standby_ready: recovery.standby_ready,
          }
        : null,
      paper: paper
        ? {
            mode: paper.mode,
            venue: paper.venue,
            fills: paper.fills,
            position: paper.position,
            pnl: Number(paper.realized_pnl ?? 0) + Number(paper.unrealized_pnl ?? 0),
            fees_paid: paper.fees_paid,
            drill_ms: paper.drill_ms ?? null,
            drill_pass: paper.drill_pass ?? null,
            recon_match: paper.recon_match ?? null,
          }
        : null,
    },
  };

  return NextResponse.json(body, { status: 200 });
}
