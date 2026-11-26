#!/usr/bin/env python3
"""Fetch REAL Deribit market data for the perp-mm backtest.

Saved under /home/z/my-project/perp-mm/data/deribit/ as raw JSON.
Politeness: <= ~15 req/s against public endpoints (Deribit non-matching
budget is 20 req/s sustained).
"""
import json
import os
import sys
import time
import urllib.request
import urllib.parse

API = "https://www.deribit.com/api/v2"
OUT = "/home/z/my-project/perp-mm/data/deribit"
NOW = int(time.time() * 1000)
H = 3600_000
D = 24 * H


def rpc(method, **params):
    qs = {"jsonrpc": "2.0", "id": 1}
    qs.update({k: v for k, v in params.items() if v is not None})
    url = f"{API}/{method}?{urllib.parse.urlencode(qs)}"
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=25) as r:
                j = json.loads(r.read().decode())
            if "error" in j:
                return {"_error": j["error"], "_params": params}
            return j["result"]
        except Exception as e:  # noqa: BLE001
            if attempt == 2:
                return {"_error": str(e), "_params": params}
            time.sleep(0.5)
    return {"_error": "unreachable"}


def save(name, obj):
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/{name}.json", "w") as f:
        json.dump(obj, f)
    return obj


def trades_page(inst, start_ms, end_ms, count=1000):
    """Page get_last_trades_by_instrument_and_time (desc, newest first)."""
    out, end, pages = [], end_ms, 0
    while pages < 80:
        r = rpc(
            "public/get_last_trades_by_instrument_and_time",
            instrument_name=inst,
            start_timestamp=start_ms,
            end_timestamp=end,
            count=count,
            sorting="desc",
            include_old="true",
        )
        if "_error" in r:
            print(f"  ! trades error {inst}: {r['_error']}")
            break
        trades = r.get("trades", [])
        if not trades:
            break
        out.extend(trades)
        oldest = trades[-1]["timestamp"]
        pages += 1
        if len(trades) < count or oldest <= start_ms:
            break
        end = oldest - 1
        time.sleep(0.08)
    out.sort(key=lambda t: t["timestamp"])
    return out, pages


def main():
    meta = {"fetched_at": NOW, "source": API}
    print("1) public/test")
    t = rpc("public/test")
    save("test", t)

    print("2) BTC-PERPETUAL order book (depth=25) + ticker + index")
    book = rpc("public/get_order_book", instrument_name="BTC-PERPETUAL", depth=25)
    save("perp_book", book)
    tick = rpc("public/ticker", instrument_name="BTC-PERPETUAL")
    save("perp_ticker", tick)
    idx = rpc("public/get_index_price", index_name="btc_usd")
    save("index_price", idx)
    print("   book ts:", book.get("timestamp"), "index:", idx.get("index_price"))

    print("3) instruments metadata (option + future)")
    opt_insts = rpc("public/get_instruments", currency="BTC", kind="option", expired="false")
    save("instruments_option", opt_insts)
    fut_insts = rpc("public/get_instruments", currency="BTC", kind="future", expired="false")
    save("instruments_future", fut_insts)
    n_opt = len(opt_insts) if isinstance(opt_insts, list) else 0
    n_fut = len(fut_insts) if isinstance(fut_insts, list) else 0
    print(f"   option instruments: {n_opt}, futures: {n_fut}")
    time.sleep(0.1)

    print("4) full BTC options chain snapshot (book summary)")
    summary = rpc("public/get_book_summary_by_currency", currency="BTC", kind="option")
    rows = summary if isinstance(summary, list) else summary.get("result", [])
    save("book_summary_option", summary)
    fut_summary = rpc("public/get_book_summary_by_currency", currency="BTC", kind="future")
    save("book_summary_future", fut_summary)
    print(f"   summary rows: {len(rows)}")

    print("5) perp trades, last 12h (paged)")
    perp_trades, pages = trades_page("BTC-PERPETUAL", NOW - 12 * H, NOW)
    save("perp_trades_12h", {"trades": perp_trades, "pages": pages})
    ts = [t["timestamp"] for t in perp_trades]
    px = [t["price"] for t in perp_trades]
    if perp_trades:
        print(f"   {len(perp_trades)} trades over {pages} pages, "
              f"{(max(ts)-min(ts))/H:.1f}h, px {min(px):.0f}..{max(px):.0f}")

    print("6) funding history 7d")
    fund = rpc(
        "public/get_funding_rate_history",
        instrument_name="BTC-PERPETUAL",
        start_timestamp=NOW - 7 * D,
        end_timestamp=NOW,
    )
    save("funding_history_7d", fund)
    res = fund if isinstance(fund, list) else fund.get("result", [])
    if isinstance(res, list) and res:
        print(f"   {len(res)} funding points, first keys: {sorted(res[0].keys())}")

    print("7) DVOL 30d hourly + historical vol 30d + index 3d 1-min")
    dvol = rpc(
        "public/get_volatility_index_data",
        currency="BTC",
        start_timestamp=NOW - 30 * D,
        end_timestamp=NOW,
        resolution=3600,
    )
    save("dvol_30d_1h", dvol)
    hv = rpc("public/get_historical_volatility", currency="BTC", start_timestamp=NOW - 30 * D, end_timestamp=NOW)
    save("hist_vol_30d", hv)
    iph = rpc(
        "public/get_index_price_history",
        index_name="btc_usd",
        start_timestamp=NOW - 3 * D,
        end_timestamp=NOW,
        resolution=60,
    )
    save("index_3d_1min", iph)
    print("   dvol points:", len(dvol.get("data", [])) if isinstance(dvol, dict) else "?",
          "hv:", len(hv.get("data", [])) if isinstance(hv, dict) else "?",
          "idx:", len(iph.get("data", [])) if isinstance(iph, dict) else "?")

    print("8) broad option trade tape (by currency, count=1000)")
    opt_tape = rpc(
        "public/get_last_trades_by_currency",
        currency="BTC",
        kind="option",
        count=1000,
        include_old="true",
    )
    ot = opt_tape.get("trades", []) if isinstance(opt_tape, dict) else []
    save("option_trades_tape", opt_tape)
    print(f"   option trades fetched: {len(ot)}")

    print("9) top option instruments by volume -> 48h trade pages")
    ranked = sorted(rows, key=lambda r: -(r.get("volume") or 0.0))
    top = [r["instrument_name"] for r in ranked[:3] if r.get("instrument_name")]
    for inst in top:
        tr, pg = trades_page(inst, NOW - 48 * H, NOW)
        save(f"opttrades_{inst.replace('-', '_')}", {"trades": tr, "pages": pg})
        print(f"   {inst}: {len(tr)} trades / {pg} pages")
        time.sleep(0.15)

    meta["perp_trade_count"] = len(perp_trades)
    meta["option_tape_count"] = len(ot)
    meta["top_instruments"] = top
    meta["index_price"] = idx.get("index_price")
    meta["perp_best"] = [book.get("bids", [])[:1], book.get("asks", [])[:1]]
    save("fetch_meta", meta)
    print("DONE. meta:", json.dumps({k: v for k, v in meta.items() if k != "source"}))


if __name__ == "__main__":
    sys.exit(main())
