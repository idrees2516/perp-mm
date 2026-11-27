"use client";

// Live market hook: polls the server-side multi-exchange hub
// (/api/market — Deribit, Bybit, OKX, Binance, Paradex + modeled Derive),
// feeds the rolling LiveCalibrator (realized sigma from the real perp tape,
// Cox fill-intensity MLE, vol-of-vol from real ATM IVs) and derives the
// auto-scaled engine calibration + per-venue profitability rows.

import { useEffect, useRef, useState, useCallback } from "react";
import { LiveCalibrator, calibrate, profitRows, venueStats, type LiveCalib } from "@/lib/engine/live";
import type { LiveMarketSnapshot, LiveVenueSnapshot, ProfitRow, VenueId, VenueStatsRow } from "@/lib/live/types";

export interface LiveMarketState {
  snap: LiveMarketSnapshot | null;
  calib: LiveCalib | null;
  profit: ProfitRow[];
  venueRows: VenueStatsRow[];
  activeVenue: VenueId;
  setActiveVenue: (v: VenueId) => void;
  hedgeVenue: VenueId;
  readyCount: number;
  lastUpdate: number;
  error: string | null;
  pollCount: number;
  refresh: () => void;
}

const PREFERRED_ACTIVE: VenueId[] = ["deribit", "bybit", "okx", "binance", "paradex"];

export function useLiveMarket(gammaStar: number, intervalMs = 2500): LiveMarketState {
  const calibRef = useRef(new LiveCalibrator());
  const [snap, setSnap] = useState<LiveMarketSnapshot | null>(null);
  const [activeVenue, setActiveVenue] = useState<VenueId>("deribit");
  const [error, setError] = useState<string | null>(null);
  const [pollCount, setPollCount] = useState(0);
  const gammaRef = useRef(gammaStar);
  gammaRef.current = gammaStar;

  // derived views (recomputed per snapshot)
  let calib: LiveCalib | null = null;
  let profit: ProfitRow[] = [];
  let venueRows: VenueStatsRow[] = [];
  let hedgeVenue: VenueId = "deribit";
  let readyCount = 0;
  if (snap) {
    venueRows = venueStats(snap);
    readyCount = venueRows.filter((r) => r.status !== "down").length;
    // active venue: user selection if it has a live chain, else preference order
    const byId = new Map<VenueId, LiveVenueSnapshot>(snap.venues.map((v) => [v.id, v]));
    let active = byId.get(activeVenue);
    if (!active || !active.ok || !active.chain.length) {
      active = PREFERRED_ACTIVE.map((id) => byId.get(id)).find((v) => v && v.ok && v.chain.length);
    }
    // hedge venue: the active venue's own perp if present, else the first live perp
    let hedge = active && active.perp ? active : snap.venues.find((v) => v.perp && v.ok);
    if (!hedge) hedge = snap.venues.find((v) => v.perp);
    hedgeVenue = hedge?.id ?? "deribit";
    if (active && hedge) {
      // feed the calibrator with the real tape
      const now = snap.serverNow;
      if (hedge.perp) calibRef.current.updatePerp(hedge.perp, now);
      const atm = active.chain[0]?.atmIv ?? 0;
      if (atm > 0) calibRef.current.updateAtm(atm, now);
      calib = calibrate(snap, active, hedge, calibRef.current, gammaRef.current);
      profit = profitRows(snap, calib, gammaRef.current);
    }
  }

  const poll = useCallback(async (wait: boolean) => {
    try {
      const res = await fetch(`/api/market${wait ? "?wait=1" : ""}`, { cache: "no-store" });
      if (!res.ok) throw new Error(`market hub ${res.status}`);
      const s = (await res.json()) as LiveMarketSnapshot;
      setSnap(s);
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setPollCount((c) => c + 1);
    }
  }, []);

  useEffect(() => {
    void poll(true);
    const iv = setInterval(() => void poll(false), intervalMs);
    return () => clearInterval(iv);
  }, [poll, intervalMs]);

  return {
    snap,
    calib,
    profit,
    venueRows,
    activeVenue,
    setActiveVenue,
    hedgeVenue,
    readyCount,
    lastUpdate: snap?.serverNow ?? 0,
    error,
    pollCount,
    refresh: () => void poll(false),
  };
}
