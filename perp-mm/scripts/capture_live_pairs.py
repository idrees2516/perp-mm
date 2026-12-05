#!/usr/bin/env python3
"""capture_live_pairs.py — fresh LIVE trade tapes for the pairs-profitability study.

Sources (all public REST/WS, no auth):
  * Coinbase Exchange (deep history, ~12k trades/pair)  — 12 blue chips
  * Deribit            (paged back ~10k trades)        — ETH-PERP + fresh BTC-PERP
  * OKX                (new-listing detection + history backfill)
  * Gate               (rolling LIVE window, forward last_id paging)
  * Bitget, Kraken     (rolling LIVE windows; Kraken snapshot-seeded)
  * Hyperliquid        (WS `trades` feed — real taker-side prints, tid-deduped;
                        reconnect + resubscribe safe)
  * Lighter            (mainnet recentTrades polling, trade_id-deduped,
                        is_maker_ask ⇒ taker direction; the mainnet host
                        WAF-blocks datacenter IPs (403) — auto-detected and
                        skipped per chunk, retried next chunk)

Output (normalized, per tape):
  data/live_pairs/<venue>__<PAIR>.json
    {"venue","pair","kind","captured_at_ms","rows","trades":[{ts,price,amount,dir}...]}
  data/live_pairs/manifest.json  (per-tape stats + provenance)

trades[] is time-ascending, deduped, `dir` = +1 taker-buy / -1 taker-sell
(side conventions auto-verified empirically per venue; Coinbase is
maker-side by convention and is flipped — verified, not assumed).

THE SANDBOX KILLS BACKGROUND PROCESSES between tool calls, so the >= 30 min
rolling window runs in RESUMABLE CHUNKS (each well inside a 10-min tool
timeout) with all accumulator state on disk:

  python3 capture_live_pairs.py base          # coinbase+deribit+okx backfill+kraken seeds (~5 min)
  python3 capture_live_pairs.py roll <min>    # ONE rolling chunk (repeat until >= ROLL_TARGET_MIN)
  python3 capture_live_pairs.py finalize      # write the rolling tapes + manifest

On a long-running host (the engine loop / systemd) the one-shot driver
is the right entrypoint — it chunks internally against the same state:

  python3 capture_live_pairs.py auto [budget_min]   # base-if-needed + roll until window >= 30 min
                                                    # (or budget spent), finalize when target met

State: data/live_pairs/state.json (deleted by finalize).
"""

import json
import os
import sys
import time
import datetime
import urllib.request
import urllib.parse
import urllib.error

try:
    import websocket as _hl_ws  # websocket-client, for the Hyperliquid trades feed
except ImportError:  # optional dependency — HL capture skips, the rest works
    _hl_ws = None

DATA = os.environ.get(
    "PERP_MM_LIVE_PAIRS",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "live_pairs"),
)
STATE = f"{DATA}/state.json"
# >= 30 min rolling LIVE window: long enough for the thin venue tapes
# (Gate/Kraken) to clear the pairs-study execution-grade bar (>= ~1,500
# 1s bars -> the held-out tail can carry a full RL execution grade).
ROLL_TARGET_MIN = 30.0

BLUE_CHIPS = ["BTC", "ETH", "SOL", "XRP", "DOGE", "ADA", "AVAX", "LINK", "LTC", "BCH", "TRX", "DOT"]
GATE_ROLL = [c + "_USDT" for c in BLUE_CHIPS] + ["BNB_USDT"]
# Kraken joins the ROLLING window (it was a 1000-trade snapshot before):
# the snapshot seeds the accumulator, then every cycle appends the fresh
# trades — the tape ends up spanning the full >= 30 min window.
KRAKEN = [
    ("XBTUSD", "BTC"), ("ETHUSD", "ETH"), ("SOLUSD", "SOL"), ("XRPUSD", "XRP"),
    ("ADAUSD", "ADA"), ("AVAXUSD", "AVAX"), ("LINKUSD", "LINK"), ("LTCUSD", "LTC"),
    ("BCHUSD", "BCH"), ("DOTUSD", "DOT"), ("DOGEUSD", "DOGE"),
]
BITGET_ROLL = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]

# ---- v0.12: the perp DEX pair (Lighter + Hyperliquid) -----------------
# Both are perp venues quoted in USDC; both feed the SAME profitability
# study + tier-pin loop as the CEX tapes (zero-fee / low-fee MM targets).
HYPERLIQUID = ["BTC", "ETH", "SOL", "DOGE", "XRP"]
HL_WS_URL = "wss://api.hyperliquid.xyz/ws"
LIGHTER = ["BTC", "ETH", "SOL", "DOGE", "XRP"]
LIGHTER_HOST = os.environ.get("LIGHTER_HOST", "https://mainnet.zklighter.elliot.ai")

UA = {"User-Agent": "Mozilla/5.0 (research-tape-capture)"}


def http_json(url, retries=3, timeout=12):
    last = None
    for _ in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode()), dict(r.headers)
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(0.6)
    print(f"    !! failed {url[:90]}: {last}")
    return None, {}


def write_tape(venue, pair, kind, trades, notes=""):
    trades.sort(key=lambda t: (t["ts"], t["price"]))
    seen, uniq = set(), []
    # dedupe on (ts, price, dir, amount) — venues have no universal id after normalization
    for t in trades:
        k = (t["ts"], round(t["price"], 8), t["dir"], round(t["amount"], 8))
        if k in seen:
            continue
        seen.add(k)
        uniq.append(t)
    trades = uniq
    if len(trades) < 50:
        print(f"    !! {venue} {pair}: only {len(trades)} trades — skipped")
        return None
    path = f"{DATA}/{venue}__{pair}.json"
    rec = {
        "venue": venue,
        "pair": pair,
        "kind": kind,
        "captured_at_ms": int(time.time() * 1000),
        "rows": len(trades),
        "first_ts": trades[0]["ts"],
        "last_ts": trades[-1]["ts"],
        "span_min": (trades[-1]["ts"] - trades[0]["ts"]) / 60000.0,
        "mean_price": sum(t["price"] for t in trades) / len(trades),
        "notes": notes,
        "trades": trades,
    }
    with open(path, "w") as f:
        json.dump(rec, f)
    print(f"    saved {venue} {pair}: {len(trades)} trades, span {rec['span_min']:.1f} min, px {rec['mean_price']:.2f}")
    return rec


def iso_ms(s):
    return int(datetime.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp() * 1000)


def side_flip_diagnostic(trades, venue, declared):
    """Empirical side-convention check (needs time-ascending order):
    if dir=+1 trades precede price DROPS, the venue reports maker side -> flip.
    Positive corr = taker side (keep)."""
    ordered = sorted(trades, key=lambda t: t["ts"])
    n = 0
    acc = 0.0
    for a, b in zip(ordered, ordered[1:]):
        d = b["price"] - a["price"]
        if d == 0:
            continue
        acc += a["dir"] * (1 if d > 0 else -1)
        n += 1
    corr = acc / n if n > 300 else 0.0
    flip = corr < -0.04
    print(f"    side diag[{venue}]: corr={corr:+.3f} over {n} -> {'FLIP (venue=maker-side)' if flip else 'keep (taker-side)'} [{declared}]")
    return flip


# ---------------------------------------------------------------- Hyperliquid WS
# The public `wss://api.hyperliquid.xyz/ws` trades feed: real prints with
# `side` ("B" = buy-taker / "A" = sell-taker), `px`, `sz`, `time` (ms) and
# `tid` for dedupe. The server pings; we answer {"method":"pong"}.
# Connection is kept open across a whole roll chunk and re-established
# (with resubscribe) on any failure — tid-dedupe makes reconnects safe.
_HL_CONN = None


def _hl_connect():
    global _HL_CONN
    if _hl_ws is None:
        return None
    try:
        ws = _hl_ws.create_connection(HL_WS_URL, timeout=10)
        for coin in HYPERLIQUID:
            ws.send(json.dumps({"method": "subscribe", "subscription": {"type": "trades", "coin": coin}}))
        _HL_CONN = ws
        return ws
    except Exception as e:  # noqa: BLE001
        print(f"    !! hyperliquid ws connect failed: {e}")
        _HL_CONN = None
        return None


def hl_pump(st, seconds=0.6):
    """Drain pending WS messages for `seconds`; record new prints."""
    global _HL_CONN
    if _hl_ws is None:
        return
    if _HL_CONN is None and _hl_connect() is None:
        return
    deadline = time.time() + seconds
    seen = {c: set(st["hl_tids"].get(c, [])) for c in HYPERLIQUID}
    n_new = 0
    while time.time() < deadline:
        _HL_CONN.settimeout(max(0.05, deadline - time.time()))
        try:
            msg = _HL_CONN.recv()
        except _hl_ws.WebSocketTimeoutException:
            break
        except Exception:  # dropped connection — reconnect next cycle
            _HL_CONN = None
            break
        try:
            d = json.loads(msg)
        except ValueError:
            continue
        if d.get("channel") == "ping":
            try:
                _HL_CONN.send("{\"method\":\"pong\"}")
            except Exception:
                _HL_CONN = None
            continue
        if d.get("channel") != "trades":
            continue
        for t in d.get("data", []):
            coin, tid = t.get("coin"), t.get("tid")
            if coin not in seen:
                continue
            if tid in seen[coin]:
                continue
            seen[coin].add(tid)
            st["hl_tids"].setdefault(coin, [])
            st["hl_tids"][coin].append(tid)
            st["hl_acc"].setdefault(coin, []).append({
                "ts": int(t["time"]),
                "price": float(t["px"]),
                "amount": float(t["sz"]),
                "dir": 1 if t.get("side") == "B" else -1,
            })
            n_new += 1
        # keep the seen-id lists bounded (last 20k prints per coin)
        for c in HYPERLIQUID:
            st["hl_tids"][c] = list(seen[c])[-20000:]


def hl_close():
    global _HL_CONN
    if _HL_CONN is not None:
        try:
            _HL_CONN.close()
        except Exception:
            pass
        _HL_CONN = None


# ---------------------------------------------------------------- Lighter
# Mainnet zk-rollup perp DEX: recentTrades (last <= 100 prints) polled
# every cycle, deduped on trade_id. `is_maker_ask` = true means the
# resting order was the ask, so the taker BOUGHT (dir +1).
# The mainnet host WAF-blocks datacenter IPs (403): after 3 consecutive
# failures the venue is skipped for the rest of the chunk (retried next
# chunk — a residential/other-region host like the deployed box works).

def poll_lighter(st):
    if st.get("lt_blocked"):
        return
    host = LIGHTER_HOST.rstrip("/")
    mids = st.get("lt_mids", {})
    if not mids:
        v, _ = http_json(f"{host}/api/v1/orderBooks", retries=1)
        if not v or "order_books" not in (v or {}):
            st["lt_fail"] = st.get("lt_fail", 0) + 1
            if st["lt_fail"] >= 3 and not mids:
                st["lt_blocked"] = True
                print("    !! lighter mainnet unreachable (403/WAF or network) — skipped this chunk")
            return
        for ob in v.get("order_books", []):
            if ob.get("market_type") == "perp" and ob.get("symbol") in LIGHTER and ob.get("status") == "active":
                mids[ob["symbol"]] = ob["market_id"]
        st["lt_mids"] = mids
        if not mids:
            st["lt_blocked"] = True
            print("    !! lighter: no active perp markets for the configured symbols")
            return
    for sym, mid in mids.items():
        v, _ = http_json(f"{host}/api/v1/recentTrades?market_id={mid}&limit=100", retries=1)
        rows = (v or {}).get("trades", [])
        if rows is None:
            continue
        ids = set(st["lt_ids"].get(sym, []))
        for t in rows:
            tid = t.get("trade_id")
            if tid in ids or t.get("type") != "trade":
                continue
            ids.add(tid)
            try:
                st["lt_acc"].setdefault(sym, []).append({
                    "ts": int(t["timestamp"]),
                    "price": float(t["price"]),
                    "amount": float(t["size"]),
                    "dir": 1 if t.get("is_maker_ask") else -1,
                })
            except (KeyError, TypeError, ValueError):
                continue
        st["lt_ids"][sym] = list(ids)[-20000:]


# ---------------------------------------------------------------- Coinbase
def capture_coinbase(pages=12):
    print("\n== Coinbase Exchange deep tapes (blue chips) ==")
    out = {}
    for ccy in BLUE_CHIPS:
        prod = f"{ccy}-USD"
        url = f"https://api.exchange.coinbase.com/products/{prod}/trades?limit=1000"
        trades, after, ids = [], None, set()
        for _ in range(pages):
            u = url + (f"&after={after}" if after else "")
            v, hdr = http_json(u)
            if not v:
                break
            if not isinstance(v, list):
                break
            for t in v:
                tid = t.get("trade_id")
                if tid in ids:
                    continue
                ids.add(tid)
                ts = iso_ms(t["time"])
                trades.append({"ts": ts, "price": float(t["price"]), "amount": float(t["size"]),
                               "dir": 1 if t.get("side") == "buy" else -1})
            after = hdr.get("cb-after")
            if not after or not v:
                break
            time.sleep(0.15)
        if len(trades) < 500:
            print(f"    !! coinbase {prod} thin ({len(trades)})")
        flip = side_flip_diagnostic(trades, f"coinbase {prod}", "coinbase REST = maker side -> flip")
        if flip:
            for t in trades:
                t["dir"] *= -1
        rec = write_tape("coinbase", f"{ccy}_USD", "spot", trades, f"{pages} pages x 1000 via cb-after")
        if rec:
            out[f"coinbase__{ccy}_USD"] = rec
        time.sleep(0.2)
    return out


# ---------------------------------------------------------------- Deribit
def capture_deribit():
    print("\n== Deribit perp tapes ==")
    out = {}
    for inst, tag in [("ETH-PERPETUAL", "ETH_PERP"), ("BTC-PERPETUAL", "BTC_PERP")]:
        url = ("https://www.deribit.com/api/v2/public/get_last_trades_by_instrument"
               f"?instrument_name={inst}&count=1000&include_old=true")
        trades, seqs = [], set()
        end_ts = None
        for page in range(10 if inst.startswith("ETH") else 4):
            u = url + (f"&end_timestamp={end_ts}" if end_ts else "")
            v, _ = http_json(u)
            trs = (v or {}).get("result", {}).get("trades", [])
            if not trs:
                break
            page_min = min(t["timestamp"] for t in trs)
            new = 0
            for t in trs:
                if t.get("trade_seq") in seqs:
                    continue
                seqs.add(t.get("trade_seq"))
                px = float(t["price"])
                trades.append({"ts": int(t["timestamp"]), "price": px,
                               "amount": float(t["amount"]) / px,  # USD contracts -> native
                               "dir": 1 if t.get("direction") == "buy" else -1})
                new += 1
            end_ts = page_min - 1
            if new == 0:
                break
            time.sleep(0.3)
        side_flip_diagnostic(trades, f"deribit {inst}", "deribit direction = taker side")
        rec = write_tape("deribit", tag, "perp", trades, "paged include_old backward; amounts USD->native")
        if rec:
            out[f"deribit__{tag}"] = rec
    return out


# ---------------------------------------------------------------- OKX new listings
def okx_new_pairs(top=4, max_age_days=30):
    v, _ = http_json("https://www.okx.com/api/v5/public/instruments?instType=SPOT")
    insts = (v or {}).get("data", [])
    now = int(time.time() * 1000)
    cand = []
    for i in insts:
        if not i.get("instId", "").endswith("-USDT"):
            continue
        age = (now - int(i.get("listTime", 0))) / 86400000.0
        if 0 < age <= max_age_days:
            cand.append((int(i["listTime"]), i["instId"]))
    cand.sort(reverse=True)
    if not cand:
        return []
    # rank candidates by 24h volume
    v, _ = http_json("https://www.okx.com/api/v5/market/tickers?instType=SPOT")
    vol = {}
    for t in (v or {}).get("data", []):
        try:
            vol[t["instId"]] = float(t.get("volCcy24h", 0) or 0)
        except ValueError:
            vol[t["instId"]] = 0.0
    ranked = sorted(cand, key=lambda c: -vol.get(c[1], 0.0))
    picked = [(iid, lt, vol.get(iid, 0.0)) for lt, iid in ranked[:top]]
    print("  new listings (last 30d, top by 24h vol):")
    for iid, lt, v24 in picked:
        print(f"    {iid:<14} listed {(now-lt)/86400000.0:4.1f}d ago, 24h vol ${v24/1e6:.1f}M")
    return picked


def capture_okx_new(pairs, pages=40):
    print("\n== OKX new-pair tapes (history backfill; live part added by the rolling window) ==")
    out = {}
    for iid, lt, v24 in pairs:
        trades, ids = [], set()
        after = None
        for _ in range(pages):
            u = f"https://www.okx.com/api/v5/market/history-trades?instId={iid}&limit=100"
            if after:
                u += f"&after={after}"
            v, _ = http_json(u)
            data = (v or {}).get("data", [])
            if not data:
                break
            for t in data:
                tid = t.get("tradeId")
                if tid in ids:
                    continue
                ids.add(tid)
                trades.append({"ts": int(t["ts"]), "price": float(t["px"]), "amount": float(t["sz"]),
                               "dir": 1 if t.get("side") == "buy" else -1})
            after = data[-1]["tradeId"]
            time.sleep(0.14)
        side_flip_diagnostic(trades, f"okx {iid}", "okx side = taker side")
        out[iid] = trades  # kept in state; merged with the live window at finalize
    return out


# ---------------------------------------------------------------- Kraken (recent 1000 -> seeds the rolling window)
def kraken_snapshot():
    """Recent-1000 snapshot per Kraken pair. Returned (NOT written) so the
    rolling window can merge it with the live accumulation and write one
    spanning tape at finalize."""
    print("\n== Kraken recent snapshots (seeds for the rolling window) ==")
    out = {}
    for kp, tag in KRAKEN:
        v, _ = http_json(f"https://api.kraken.com/0/public/Trades?pair={kp}&count=1000")
        res = (v or {}).get("result", {})
        rows = None
        for k in list(res.keys()):
            if k != "last":
                rows = res[k]
        if not rows:
            print(f"    !! kraken {kp}: no rows")
            continue
        trades = [{"ts": int(float(r[2]) * 1000), "price": float(r[0]), "amount": float(r[1]),
                   "dir": 1 if r[3] == "b" else -1} for r in rows]
        side_flip_diagnostic(trades, f"kraken {kp}", "kraken b/s = taker side")
        out[tag] = trades
        time.sleep(1.0)  # Kraken public endpoints: stay well under 1 req/s
    return out


# ---------------------------------------------------------------- rolling state
def tkey(t):
    return [t["ts"], round(t["price"], 8), t["dir"], round(t["amount"], 8)]


def key_of(ts, price, dir_, amount):
    return [ts, round(price, 8), dir_, round(amount, 8)]


def new_state():
    return {
        "roll_start_ms": None,
        "roll_seconds": 0.0,
        "okx_backfill": {},   # iid -> trades
        "kraken_seed": {},    # tag -> trades
        "gate_acc": {p: [] for p in GATE_ROLL},
        "gate_last": {p: None for p in GATE_ROLL},
        "okx_acc": {},        # iid -> trades (backfill + live)
        "bg_acc": {s: [] for s in BITGET_ROLL},
        "kr_acc": {},         # tag -> trades (seed + live)
        # v0.12: perp DEX venues
        "hl_acc": {c: [] for c in HYPERLIQUID},   # coin -> trades
        "hl_tids": {c: [] for c in HYPERLIQUID},  # coin -> seen trade ids
        "lt_acc": {},         # lighter symbol -> trades
        "lt_ids": {},         # lighter symbol -> seen trade_ids
        "lt_mids": {},        # lighter symbol -> market_id (resolved live)
        "lt_fail": 0,
        "lt_blocked": False,  # mainnet WAF-blocked this host — skip, retry next chunk
        "seen": {             # dedupe sets, JSON-serialized as lists
            "gate_ids": {p: [] for p in GATE_ROLL},
            "okx_ids": {},
            "bg_ids": {s: [] for s in BITGET_ROLL},
            "kr_keys": {},
        },
    }


def ensure_new_venues(st):
    """Old-state compat: add the v0.12 keys when loading a state file
    written before Lighter/Hyperliquid joined the rolling window."""
    fresh = new_state()
    for k in ("hl_acc", "hl_tids", "lt_acc", "lt_ids", "lt_mids", "lt_fail", "lt_blocked"):
        st.setdefault(k, json.loads(json.dumps(fresh[k])))
    return st


def load_state():
    if os.path.exists(STATE):
        with open(STATE) as f:
            return ensure_new_venues(json.load(f))
    return None


def save_state(st):
    with open(STATE, "w") as f:
        json.dump(st, f)


def seed_from_base(okx_new_map, kr_seed):
    """Build the initial rolling state from the base capture."""
    st = new_state()
    st["okx_backfill"] = okx_new_map
    st["kraken_seed"] = kr_seed
    st["okx_acc"] = {iid: list(tr) for iid, tr in okx_new_map.items()}
    for tag, tr in kr_seed.items():
        st["kr_acc"][tag] = list(tr)
        st["seen"]["kr_keys"][tag] = [tkey(t) for t in tr]
    return st


def poll_gate(st):
    for p in GATE_ROLL:
        u = "https://api.gateio.ws/api/v4/spot/trades?" + urllib.parse.urlencode(
            {"currency_pair": p, "limit": 1000})
        if st["gate_last"][p]:
            u += f"&last_id={st['gate_last'][p]}"
        v, _ = http_json(u, retries=1)
        if not v:
            continue
        ids = set(st["seen"]["gate_ids"][p])
        for t in v:
            if t["id"] in ids:
                continue
            ids.add(t["id"])
            st["gate_acc"][p].append({"ts": int(float(t["create_time_ms"])), "price": float(t["price"]),
                                      "amount": float(t["amount"]), "dir": 1 if t.get("side") == "buy" else -1})
            if st["gate_last"][p] is None or t["id"] > st["gate_last"][p]:
                st["gate_last"][p] = t["id"]
        st["seen"]["gate_ids"][p] = list(ids)


def poll_okx(st):
    for iid in st["okx_acc"]:
        v, _ = http_json(f"https://www.okx.com/api/v5/market/trades?instId={iid}&limit=500", retries=1)
        ids = set(st["seen"]["okx_ids"].get(iid, []))
        backfill_seen = {tuple(k) for k in [[t["ts"], round(t["price"], 8), t["dir"], round(t["amount"], 8)] for t in st["okx_backfill"].get(iid, [])]}
        for t in (v or {}).get("data", []):
            fid = t.get("tradeId")
            if fid in ids:
                continue
            ids.add(fid)
            rec = {"ts": int(t["ts"]), "price": float(t["px"]), "amount": float(t["sz"]),
                   "dir": 1 if t.get("side") == "buy" else -1}
            if tuple(tkey(rec)) in backfill_seen:
                continue
            st["okx_acc"][iid].append(rec)
        st["seen"]["okx_ids"][iid] = list(ids)


def poll_bitget(st):
    for s in BITGET_ROLL:
        v, _ = http_json(f"https://api.bitget.com/api/v2/spot/market/fills?symbol={s}&limit=500", retries=1)
        rows = (v or {}).get("data", []) or []
        if isinstance(rows, dict):
            rows = rows.get("list", [])
        ids = set(st["seen"]["bg_ids"][s])
        for t in rows:
            fid = t.get("fillId") or t.get("tradeId") or t.get("ts")
            if fid in ids:
                continue
            ids.add(fid)
            st["bg_acc"][s].append({"ts": int(float(t["ts"])), "price": float(t["price"]),
                                    "amount": float(t.get("size", t.get("amount", 0))),
                                    "dir": 1 if t.get("side") == "buy" else -1})
        st["seen"]["bg_ids"][s] = list(ids)


def poll_kraken(st):
    # Kraken public REST is tier-limited (~1 req/s): pace the pairs out
    for kp, tag in KRAKEN:
        if tag not in st["kr_acc"]:
            continue
        v, _ = http_json(f"https://api.kraken.com/0/public/Trades?pair={kp}&count=1000", retries=1)
        res = (v or {}).get("result", {})
        rows = None
        for k in list(res.keys()):
            if k != "last":
                rows = res[k]
        if not rows:
            continue
        seen = {tuple(k) for k in st["seen"]["kr_keys"][tag]}
        for r in rows:
            key = tuple(key_of(int(float(r[2]) * 1000), float(r[0]), 1 if r[3] == "b" else -1, float(r[1])))
            if key in seen:
                continue
            seen.add(key)
            st["kr_acc"][tag].append({"ts": key[0], "price": key[1], "amount": key[3], "dir": key[2]})
        st["seen"]["kr_keys"][tag] = [list(k) for k in seen]


def cmd_base():
    os.makedirs(DATA, exist_ok=True)
    print(f"capture_live_pairs.py base — {time.strftime('%Y-%m-%d %H:%M:%S')}")
    capture_coinbase()
    capture_deribit()
    newp = okx_new_pairs()
    okx_new_map = capture_okx_new(newp)
    kr_seed = kraken_snapshot()
    st = seed_from_base(okx_new_map, kr_seed)
    save_state(st)
    total = sum(len(a) for a in st["gate_acc"].values()) + sum(len(a) for a in st["kr_acc"].values()) \
        + sum(len(a) for a in st["okx_acc"].values()) + sum(len(a) for a in st["bg_acc"].values())
    print(f"\nbase done — rolling state seeded ({total} trades buffered) -> {STATE}")
    print(f"now run: capture_live_pairs.py roll <minutes>  (repeat until >= {ROLL_TARGET_MIN:.0f} min total)")


def cmd_roll(minutes):
    st = load_state()
    if st is None:
        print("no state — run `base` first")
        return
    if st["roll_start_ms"] is None:
        st["roll_start_ms"] = int(time.time() * 1000)
        print(f"rolling window START {time.strftime('%H:%M:%S')} (target {ROLL_TARGET_MIN:.0f} min)")
    elapsed_total = (time.time() * 1000 - st["roll_start_ms"]) / 1000.0
    print(f"rolling chunk: {minutes:.1f} min this call · window elapsed {elapsed_total/60:.1f}/{ROLL_TARGET_MIN:.0f} min total")
    t0 = time.time()
    cycle = 0
    last_report = 0.0
    while time.time() - t0 < minutes * 60:
        poll_gate(st)
        poll_okx(st)
        poll_bitget(st)
        poll_kraken(st)
        poll_lighter(st)
        hl_pump(st, seconds=0.8)
        cycle += 1
        done = int(time.time() - t0)
        if done - last_report >= 60 or time.time() - t0 >= minutes * 60 - 1:
            last_report = float(done)
            counts = " ".join(f"{p.split('_')[0]}:{len(st['gate_acc'][p])}" for p in GATE_ROLL[:4])
            kr_counts = " ".join(f"{t}:{len(st['kr_acc'].get(t, []))}" for _, t in KRAKEN[:4])
            hl_counts = " ".join(f"{c}:{len(st['hl_acc'].get(c, []))}" for c in HYPERLIQUID[:3])
            lt_counts = " ".join(f"{s}:{len(st['lt_acc'].get(s, []))}" for s in LIGHTER[:3])
            print(f"  cycle {cycle} t+{done:4d}s gate[{counts}] kraken[{kr_counts}] "
                  f"okx-new[{sum(len(a) for a in st['okx_acc'].values())}] bitget[{sum(len(a) for a in st['bg_acc'].values())}] "
                  f"hl[{hl_counts}] lighter[{lt_counts}{'' if st.get('lt_blocked') else '+'}]")
        time.sleep(2.0)
    hl_close()
    st["roll_seconds"] = (time.time() * 1000 - st["roll_start_ms"]) / 1000.0
    save_state(st)
    print(f"chunk done — window total {st['roll_seconds']/60:.1f} min, state saved ({os.path.getsize(STATE)/1e6:.1f} MB)")


def apply_side_fix(venue_label, declared, trades):
    """Run the empirical side-convention diagnostic and APPLY the flip when
    it says the venue reports maker-side trades (the dir sign then denotes
    the TAKER on every tape we write)."""
    if side_flip_diagnostic(trades, venue_label, declared):
        for t in trades:
            t["dir"] *= -1
        print(f"    -> flipped dir on {venue_label} (empirical maker-side)")


def cmd_finalize():
    st = load_state()
    if st is None:
        print("no state — nothing to finalize")
        return
    roll_min = st["roll_seconds"] / 60.0
    print(f"\n== finalize: writing rolling tapes (window {roll_min:.1f} min) ==")
    out = {}
    for p in GATE_ROLL:
        if len(st["gate_acc"][p]) >= 50:
            apply_side_fix(f"gate {p}", "gate side = taker side", st["gate_acc"][p])
            rec = write_tape("gate", p, "spot", st["gate_acc"][p], f"LIVE rolling {roll_min:.1f} min window")
            if rec:
                out[f"gate__{p}"] = rec
    for iid, trs in st["okx_acc"].items():
        if len(trs) >= 50:
            apply_side_fix(f"okx {iid}", "okx side = taker side", trs)
            pair = iid.replace("-", "_")
            rec = write_tape("okx", pair, "spot", trs, f"OKX new listing tape (backfill + LIVE {roll_min:.1f} min)")
            if rec:
                out[f"okx__{pair}"] = rec
    for s in BITGET_ROLL:
        if len(st["bg_acc"][s]) >= 50:
            apply_side_fix(f"bitget {s}", "bitget fills side = taker side", st["bg_acc"][s])
            pair = s.replace("USDT", "_USDT")
            rec = write_tape("bitget", pair, "spot", st["bg_acc"][s], f"LIVE rolling {roll_min:.1f} min window")
            if rec:
                out[f"bitget__{pair}"] = rec
    for tag, trs in st["kr_acc"].items():
        if len(trs) >= 50:
            apply_side_fix(f"kraken {tag}", "kraken b/s = taker side", trs)
            rec = write_tape("kraken", f"{tag}_USD", "spot", trs,
                             f"snapshot seed + LIVE rolling {roll_min:.1f} min window")
            if rec:
                out[f"kraken__{tag}_USD"] = rec
    # v0.12: the perp DEX pair — hyperliquid (WS trades) + lighter
    # (recentTrades polling; empty when the host is WAF-blocked)
    for coin, trs in st.get("hl_acc", {}).items():
        if len(trs) >= 50:
            apply_side_fix(f"hyperliquid {coin}", "hl side=B is taker-buy", trs)
            rec = write_tape("hyperliquid", f"{coin}_USDC", "perp", trs,
                             f"WS trades feed, LIVE rolling {roll_min:.1f} min window")
            if rec:
                out[f"hyperliquid__{coin}_USDC"] = rec
    for sym, trs in st.get("lt_acc", {}).items():
        if len(trs) >= 50:
            apply_side_fix(f"lighter {sym}", "lighter is_maker_ask ⇒ taker-buy", trs)
            rec = write_tape("lighter", f"{sym}_USDC", "perp", trs,
                             f"recentTrades polling, LIVE rolling {roll_min:.1f} min window (zero-fee venue)")
            if rec:
                out[f"lighter__{sym}_USDC"] = rec
        elif trs:
            print(f"    !! lighter {sym}: only {len(trs)} trades — skipped (needs >= 50)")

    # rebuild the manifest from every tape on disk
    manifest = {"captured_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "rolling_window_min": round(roll_min, 1),
                "tapes": {}}
    for fn in sorted(os.listdir(DATA)):
        if not fn.endswith(".json") or fn in ("manifest.json", "state.json"):
            continue
        with open(f"{DATA}/{fn}") as f:
            rec = json.load(f)
        manifest["tapes"][fn[:-5]] = {k: v for k, v in rec.items() if k != "trades"}
    with open(f"{DATA}/manifest.json", "w") as f:
        json.dump(manifest, f, indent=1)
    os.remove(STATE)
    print(f"\nmanifest: {len(manifest['tapes'])} tapes -> {DATA}/manifest.json (state.json removed)")
    print("done.")


def cmd_auto(budget_minutes=20.0):
    """One-shot driver for long-running hosts (the engine loop):
    base-if-no-state, then roll internally until the >= 30-min window
    target is met or the invocation budget is spent, then finalize when
    the target is met. Fail-closed: a crash mid-way keeps the state, the
    next invocation picks the window up where it left off."""
    st = load_state()
    if st is None:
        print("auto: no state — running base first")
        cmd_base()
        st = load_state()
        if st is None:
            print("auto: base failed to create state — aborting")
            return
    already = (st.get("roll_seconds") or 0.0) / 60.0
    if already >= ROLL_TARGET_MIN:
        print(f"auto: window already {already:.1f} min >= {ROLL_TARGET_MIN:.0f} — finalizing")
        cmd_finalize()
        return
    remaining_window = ROLL_TARGET_MIN - already
    roll_for = min(budget_minutes, remaining_window)
    print(f"auto: window {already:.1f}/{ROLL_TARGET_MIN:.0f} min — rolling {roll_for:.1f} min this invocation")
    cmd_roll(roll_for)
    st = load_state()
    if st is None:
        print("auto: state lost after roll")
        return
    now_min = (st.get("roll_seconds") or 0.0) / 60.0
    if now_min >= ROLL_TARGET_MIN:
        print(f"auto: window {now_min:.1f} min — finalizing")
        cmd_finalize()
    else:
        print(f"auto: window {now_min:.1f}/{ROLL_TARGET_MIN:.0f} min — state kept, next auto call extends it")


def main():
    os.makedirs(DATA, exist_ok=True)
    if len(sys.argv) < 2:
        print(__doc__)
        return
    cmd = sys.argv[1]
    if cmd == "base":
        cmd_base()
    elif cmd == "roll":
        minutes = float(sys.argv[2]) if len(sys.argv) > 2 else 7.0
        cmd_roll(minutes)
    elif cmd == "finalize":
        cmd_finalize()
    elif cmd == "auto":
        budget = float(sys.argv[2]) if len(sys.argv) > 2 else 20.0
        cmd_auto(budget)
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
