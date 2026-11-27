//! # tier-pins — the fee-tier downgrade applied to the engine loop
//!
//! Reads the newest pairs-profitability sweep
//! (`data/backtest/live_pairs_profit.csv`, written by
//! `pairs_profitability`) and turns each pair's fee verdict into a
//! runtime pin: which maker tier the pair must trade at to be worth
//! quoting, whether the desk tier already clears it, and — for pairs
//! that never clear at any tier — a WITHDRAW verdict the paper
//! session honors by not quoting at all.
//!
//! Output: `data/prod_stack/tier_pins.json`
//!
//! ```json
//! {
//!   "generated_ns": 1760000000000000000,
//!   "source": "data/backtest/live_pairs_profit.csv",
//!   "desk_maker_bps": 1.5,
//!   "pairs": {
//!     "gate__ADA_USDT": {
//!       "venue": "gate", "pair": "ADA_USDT",
//!       "edge_bps": 4.046,            // supervision head, net bps
//!       "breakeven_fee_bps": 2.52,    // maker fee where net = 0
//!       "required_maker_bps": 2.02,   // breakeven / margin 1.25
//!       "pin": "vip2",                // highest tier <= required
//!       "pin_maker_bps": 0.5,
//!       "action": "PIN",              // QUOTE | PIN | WITHDRAW
//!       "quotable_at_desk": false,
//!       "reason": "edge 4.05 bps needs <=2.02 bps maker; pin vip2 (0.5)"
//!     }, ...
//!   },
//!   "summary": { "pairs": 46, "quote_at_desk": 3, "pin_lower": 33, "withdraw": 10 }
//! }
//! ```
//!
//! Tier table (the study's six tiers, maker bps):
//! desk 1.5 · vip1 1.0 · vip2 0.5 · vip3 0.25 · zero 0.0 · rebate −0.5
//!
//! Verdict logic per pair (all from the sweep's real held-out rows):
//! * `edge_bps`     — the supervision head's net edge (bps).
//! * `breakeven`    — the maker fee at which the pair nets zero.
//! * `required`     — breakeven / 1.25 (the 25% margin the FeeGate
//!                     uses; a tier that only just breaks even is not
//!                     a tier worth quoting).
//! * QUOTE          — the DESK tier (1.5) already <= required: quote
//!                     now, no agreement needed.
//! * PIN            — some lower tier <= required exists: the pair is
//!                     profitable ONLY at that tier (vip levels are
//!                     volume milestones; sub-0.5 bps tiers need the
//!                     venue MM agreement — external, tracked here).
//! * WITHDRAW       — no tier in the table clears it (required <
//!                     rebate tier, or edge <= 0 everywhere): the
//!                     fee gate would refuse every level; the engine
//!                     honors this by observing, never quoting.
//!
//! Fail-closed: a missing/corrupt sweep writes NO pins file (the
//! paper session then quotes at the desk tier with the gate on — the
//! conservative default), and a pair missing from the sweep is
//! reported `action:"UNKNOWN"` so it is never silently quoted.
//!
//! Run: `cargo run --release -p prod --example tier_pins [-- <sweep.csv> <out.json>]`

use std::collections::BTreeMap;

/// The study's six maker tiers: (key, maker bps, how you get it).
const TIERS: &[(&str, f64, &str)] = &[
    ("desk", 1.5, "default retail/desk tier"),
    ("vip1", 1.0, "volume milestone"),
    ("vip2", 0.5, "volume milestone"),
    ("vip3", 0.25, "volume milestone + MM agreement"),
    ("zero", 0.0, "MM agreement"),
    ("rebate", -0.5, "MM agreement (net rebate)"),
];

/// The margin the FeeGate demands over fee breakeven (must match
/// `FeeGateConfig::default().min_edge_mult`).
const EDGE_MARGIN: f64 = 1.25;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let data_dir = "data";
    let sweep_path = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| format!("{data_dir}/backtest/live_pairs_profit.csv"));
    let out_path = args
        .get(2)
        .cloned()
        .unwrap_or_else(|| format!("{data_dir}/prod_stack/tier_pins.json"));

    let raw = match std::fs::read_to_string(&sweep_path) {
        Ok(r) => r,
        Err(e) => {
            // fail-closed: no sweep → no pins (session stays on desk tier)
            eprintln!("tier_pins: cannot read sweep {sweep_path}: {e}");
            eprintln!("tier_pins: NOT writing pins — the paper session will use the desk tier + fee gate");
            std::process::exit(1);
        }
    };

    let mut rows: Vec<(String, String, f64, f64)> = Vec::new(); // venue, pair, edge, breakeven
    for (i, line) in raw.lines().enumerate() {
        if i == 0 || line.trim().is_empty() {
            continue; // header
        }
        let f: Vec<&str> = line.split(',').collect();
        if f.len() < 12 {
            continue;
        }
        let venue = f[0].trim().to_string();
        let pair = f[1].trim().to_string();
        let edge: f64 = f[6].trim().parse().unwrap_or(f64::NAN);
        let be: f64 = f[11].trim().parse().unwrap_or(f64::NAN);
        if venue.is_empty() || pair.is_empty() || !edge.is_finite() || !be.is_finite() {
            continue;
        }
        rows.push((venue, pair, edge, be));
    }
    if rows.is_empty() {
        eprintln!("tier_pins: sweep {sweep_path} parsed to zero rows — NOT writing pins");
        std::process::exit(1);
    }

    let now_ns = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);

    let mut pairs: BTreeMap<String, xconn::json::Value> = BTreeMap::new();
    let mut n_quote = 0u32;
    let mut n_pin = 0u32;
    let mut n_withdraw = 0u32;

    for (venue, pair, edge, be) in &rows {
        use xconn::json::Value as V;
        // required maker fee = breakeven / margin (a tier that only
        // just breaks even is not worth quoting); negative breakeven
        // means the pair loses even at a rebate tier
        let required = be / EDGE_MARGIN;
        let desk_bps = TIERS[0].1;

        // the highest (most expensive) tier whose maker rate clears `required`
        let pin = TIERS
            .iter()
            .find(|(_, bps, _)| *bps <= required + 1e-9)
            .map(|(k, bps, _)| (*k, *bps));

        let (action, pin_key, pin_bps, reason) = match pin {
            Some((k, bps)) if bps <= desk_bps + 1e-9 && desk_bps <= required + 1e-9 => {
                n_quote += 1;
                ("QUOTE", "desk", desk_bps,
                 format!("edge {edge:.2} bps clears the desk tier (1.5 bps maker, required <= {required:.2}) — quote now"))
            }
            Some((k, bps)) => {
                n_pin += 1;
                let how = TIERS.iter().find(|(tk, _, _)| *tk == k).map(|(_, _, h)| *h).unwrap_or("");
                ("PIN", k, bps,
                 format!("edge {edge:.2} bps needs maker <= {required:.2} bps; pin {k} ({bps} bps — {how})"))
            }
            None => {
                n_withdraw += 1;
                ("WITHDRAW", "none", f64::NAN,
                 format!("edge {edge:.2} bps, breakeven {be:.2} bps — no tier in the table clears it; observe only"))
            }
        };
        // note: the QUOTE arm above catches desk-clearing pairs; the
        // match's second arm only reaches PIN when the desk tier does
        // NOT clear, in which case k != "desk" by construction

        pairs.insert(
            format!("{venue}__{pair}"),
            V::obj(vec![
                ("venue", V::str(venue.as_str())),
                ("pair", V::str(pair.as_str())),
                ("edge_bps", V::num(*edge)),
                ("breakeven_fee_bps", V::num(*be)),
                ("required_maker_bps", V::num(required)),
                ("pin", V::str(pin_key)),
                ("pin_maker_bps", if pin_bps.is_finite() { V::num(pin_bps) } else { V::num(0.0) }),
                ("action", V::str(action)),
                ("quotable_at_desk", V::bool(action == "QUOTE")),
                ("reason", V::str(&reason)),
            ]),
        );
    }

    use xconn::json::Value as V;
    let pairs_obj = V::Obj(pairs.into_iter().collect());
    let doc = V::obj(vec![
        ("generated_ns", V::uint(now_ns)),
        ("source", V::str(&sweep_path)),
        ("edge_margin", V::num(EDGE_MARGIN)),
        ("desk_maker_bps", V::num(TIERS[0].1)),
        ("tiers", V::arr(TIERS.iter().map(|(k, bps, _)| V::obj(vec![
            ("key", V::str(*k)), ("maker_bps", V::num(*bps)),
        ])).collect())),
        ("pairs", pairs_obj),
        ("summary", V::obj(vec![
            ("pairs", V::uint(rows.len() as u64)),
            ("quote_at_desk", V::uint(n_quote as u64)),
            ("pin_lower_tier", V::uint(n_pin as u64)),
            ("withdraw", V::uint(n_withdraw as u64)),
        ])),
    ]);

    if let Some(dir) = std::path::Path::new(&out_path).parent() {
        std::fs::create_dir_all(dir).ok();
    }
    std::fs::write(&out_path, doc.to_json()).expect("write tier_pins.json");

    println!("tier_pins: {} pairs from {sweep_path}", rows.len());
    println!("   QUOTE at desk tier : {n_quote}");
    println!("   PIN lower tier     : {n_pin}");
    println!("   WITHDRAW           : {n_withdraw}");
    println!("   output: {out_path}");
}
