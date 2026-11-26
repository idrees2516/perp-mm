#!/usr/bin/env python3
"""Live connectivity probes against real exchange APIs (public data).

Proves the perp-mm connectors can talk to: Derive (ex-Lyra), Paradex,
Aevo, OKX, Binance options. Deribit is covered by fetch_deribit.py.
Saved under /home/z/my-project/perp-mm/data/probes/.
"""
import json
import os
import urllib.request
import urllib.parse

OUT = "/home/z/my-project/perp-mm/data/probes"
RESULTS = {}


def req(name, url, body=None, timeout=20):
    """GET or POST (JSON body). Returns dict or raises."""
    data = None
    headers = {"User-Agent": "perp-mm-probe/1.0"}
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    r = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def probe(name, fn):
    try:
        res = fn()
        RESULTS[name] = {"ok": True, "summary": res}
        print(f"[OK]   {name}: {res}")
    except Exception as e:  # noqa: BLE001
        RESULTS[name] = {"ok": False, "error": str(e)[:300]}
        print(f"[FAIL] {name}: {str(e)[:200]}")


def derive_call(method, params=None):
    """Derive v3: path-based JSON-RPC, params go FLAT in the POST body."""
    def f():
        return req("derive", f"https://api.derive.xyz/v3/{method}",
                  body=params if params is not None else {})
    return f


def main():
    os.makedirs(OUT, exist_ok=True)

    # ---- Derive (v3 path-based JSON-RPC, flat params) ----
    def derive():
        t = req("derive", "https://api.derive.xyz/v3/public/get_time", body={})
        perps = req("derive", "https://api.derive.xyz/v3/public/get_all_instruments",
                    body={"currency": "BTC", "expired": False, "instrument_type": "perp"})
        insts = perps.get("result", {}).get("instruments", [])
        opts = req("derive", "https://api.derive.xyz/v3/public/get_all_instruments",
                   body={"currency": "BTC", "expired": False, "instrument_type": "option"})
        insts_opt = opts.get("result", {}).get("instruments", [])
        with open(f"{OUT}/derive_perp_instrument.json", "w") as f:
            json.dump(insts[:2], f, indent=1)
        tick = req("derive", "https://api.derive.xyz/v3/public/get_ticker",
                   body={"instrument_name": "BTC-PERP"})
        tt = tick.get("result", {})
        with open(f"{OUT}/derive_ticker.json", "w") as f:
            json.dump(tick, f, indent=1)
        fund = "?"
        try:
            fh = req("derive", "https://api.derive.xyz/v3/public/get_funding_rate_history",
                     body={"instrument_name": "BTC-PERP"})
            with open(f"{OUT}/derive_funding.json", "w") as f:
                json.dump(fh, f, indent=1)
            fr = fh.get("result", [])
            fund = f"{len(fr) if isinstance(fr, list) else 'dict'} points"
        except Exception as e:  # noqa: BLE001
            fund = f"failed: {str(e)[:80]}"
        return (f"server_time ok; BTC instruments: perps={len(insts)} options={len(insts_opt)}; "
                f"BTC-PERP b/a={tt.get('b')}/{tt.get('a')} mark={tt.get('M')} index={tt.get('I')} "
                f"funding_rate={tt.get('f')} oi={tt.get('stats', {}).get('oi')}; funding_history: {fund}")
    probe("derive", derive)

    def derive_testnet():
        j = req("derive", "https://testnet.api.derive.xyz/v3/public/get_time", body={})
        return f"testnet time ok: {j.get('result')}"
    probe("derive_testnet", derive_testnet)

    # ---- Paradex ----
    def paradex():
        j = req("paradex", "https://api.prod.paradex.trade/v1/markets/")
        res = j.get("results", [])
        kinds = {}
        for m in res:
            kinds[m.get("asset_kind")] = kinds.get(m.get("asset_kind"), 0) + 1
        perp = next((m for m in res if m.get("symbol") == "BTC-USD-PERP"), None)
        out = f"markets: {len(res)}; by kind: {kinds}; BTC-USD-PERP tick={perp.get('price_tick_size') if perp else '?'}"
        try:
            b = req("paradex", "https://api.prod.paradex.trade/v1/orderbook/BTC-USD-PERP")
            with open(f"{OUT}/paradex_perp_book.json", "w") as f:
                json.dump(b, f, indent=1)
            bids, asks = b.get("bids", []), b.get("asks", [])
            out += f"; perp book: {len(bids)}x{len(asks)} levels, best {bids[0] if bids else None}/{asks[-1] if asks else None}"
        except Exception as e:  # noqa: BLE001
            out += f"; perp book failed: {str(e)[:100]}"
        try:
            opts = [m for m in res if m.get("asset_kind") == "OPTION" and m.get("base_currency") == "BTC"]
            if opts:
                sym = opts[0]["symbol"]
                ob = req("paradex", f"https://api.prod.paradex.trade/v1/orderbook/{urllib.parse.quote(sym)}")
                with open(f"{OUT}/paradex_option_book.json", "w") as f:
                    json.dump(ob, f, indent=1)
                out += f"; option book {sym}: {len(ob.get('bids', []))}x{len(ob.get('asks', []))}"
        except Exception as e:  # noqa: BLE001
            out += f"; option book failed: {str(e)[:100]}"
        return out
    probe("paradex", paradex)

    # ---- Aevo ----
    def aevo():
        p = req("aevo", "https://api.aevo.xyz/ping")
        out = f"ping: {p}"
        try:
            m = req("aevo", "https://api.aevo.xyz/markets")
            with open(f"{OUT}/aevo_markets.json", "w") as f:
                json.dump(m[:5] if isinstance(m, list) else m, f, indent=1)
            out += f"; markets: {len(m) if isinstance(m, list) else type(m).__name__}"
        except Exception as e:  # noqa: BLE001
            out += f"; markets failed: {str(e)[:100]}"
        return out
    probe("aevo", aevo)

    # ---- OKX ----
    def okx():
        j = req("okx", "https://www.okx.com/api/v5/public/instruments?instType=OPTION&uly=BTC-USD")
        rows = j.get("data", [])
        out = f"BTC-USD option instruments: {len(rows)}"
        if rows:
            out += f" (e.g. {rows[0].get('instId')})"
        b = req("okx", "https://www.okx.com/api/v5/market/books?instId=BTC-USD-SWAP&sz=20")
        bd = b.get("data", [{}])[0]
        out += f"; BTC-USDT-SWAP book {len(bd.get('bids', []))}x{len(bd.get('asks', []))} best {bd.get('bids', [['?']])[0][0]}/{bd.get('asks', [['?']])[-1][0]}"
        with open(f"{OUT}/okx_book.json", "w") as f:
            json.dump(b, f, indent=1)
        return out
    probe("okx", okx)

    # ---- Binance options (eapi) ----
    def binance():
        t = req("binance", "https://eapi.binance.com/eapi/v1/time")
        out = f"time: {t}"
        j = req("binance", "https://eapi.binance.com/eapi/v1/exchangeInfo")
        syms = j.get("optionSymbols", [])
        btc = [s for s in syms if s.get("underlying") == "BTC"]
        out += f"; option symbols: {len(syms)} total, {len(btc)} BTC"
        with open(f"{OUT}/binance_exchangeinfo_sample.json", "w") as f:
            json.dump(j.get("optionContracts", [])[:5], f, indent=1)
        return out
    probe("binance_options", binance)

    with open(f"{OUT}/probe_results.json", "w") as f:
        json.dump(RESULTS, f, indent=1)
    n_ok = sum(1 for v in RESULTS.values() if v["ok"])
    print(f"\n{n_ok}/{len(RESULTS)} venue probes OK -> {OUT}/probe_results.json")


if __name__ == "__main__":
    main()
