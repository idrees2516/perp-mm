// Production endpoint: serves the state snapshot produced by the Rust
// prod-stack run (`cargo run -p prod --example prod_stack`) — the
// production-readiness layer: kill switch, pre-trade gate stats,
// rate-limit budgets, feed watchdog, latency rings, reconciliation,
// secrets/rotation, policy registry + walk-forward gate + canary,
// drift alarms, shadow-mode fills, fee tiers, PnL attribution,
// compliance metrics, alerts, audit tail, and the P0/P1/P2 readiness
// checklist. The Production tab renders this next to the live venue
// hub so every number comes from the same Rust stack that would run
// in production.

import { NextResponse } from "next/server";
import { readFileSync, existsSync, statSync } from "node:fs";
import { join } from "node:path";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";

function dataDir(): string {
  return process.env.PERP_MM_DATA ?? "/home/z/my-project/perp-mm/data";
}

function readJson(rel: string): unknown | null {
  const p = join(dataDir(), rel);
  if (!existsSync(p)) return null;
  try {
    return JSON.parse(readFileSync(p, "utf8"));
  } catch {
    return null;
  }
}

function readText(rel: string): string | null {
  const p = join(dataDir(), rel);
  if (!existsSync(p)) return null;
  try {
    return readFileSync(p, "utf8");
  } catch {
    return null;
  }
}

function fileSize(rel: string): number | null {
  const p = join(dataDir(), rel);
  if (!existsSync(p)) return null;
  try {
    return statSync(p).size;
  } catch {
    return null;
  }
}

export async function GET() {
  const state = readJson("prod_stack/prod_state.json") as Record<string, unknown> | null;
  if (!state) {
    return NextResponse.json(
      {
        ready: false,
        reason:
          "no prod_state.json — run `cargo run --release -p prod --example prod_stack` to generate the production-stack session",
      },
      { status: 200 }
    );
  }
  const wal = readText("prod_stack/wal.jsonl");
  const attributionCsv = readText("prod_stack/attribution.csv");
  // v0.10 — the fee-tier pins (sweep verdicts → per-pair maker tiers)
  // and the fee-aware paper-session facts (tier_pin + fee_gate).
  const tierPins = readJson("prod_stack/tier_pins.json");
  const paperSession = readJson("prod_stack/session.json");
  return NextResponse.json({
    ready: true,
    state,
    tierPins,
    paperSession,
    wal: {
      lines: wal ? wal.trim().split("\n").length : 0,
      bytes: fileSize("prod_stack/wal.jsonl"),
      // first and last journal event kinds for the lifecycle strip
      first: wal ? safeKind(wal.trim().split("\n")[0]) : null,
      last: wal ? safeKind(wal.trim().split("\n").slice(-1)[0]) : null,
    },
    attributionCsv,
  });
}

function safeKind(line: string): string | null {
  try {
    const v = JSON.parse(line);
    return v?.ev?.t ?? null;
  } catch {
    return null;
  }
}
