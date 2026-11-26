//! RL tuning of the market-making engine — PPO on the `TuneEnv`,
//! with the simulated venue CALIBRATED TO REAL DERIBIT DATA:
//! realized sigma from the 80,000-trade tape, real funding rates,
//! the verified fee schedule.
//!
//! ```text
//! train (fresh seeds)  ->  evaluate held-out seeds 5000..5039
//!                         + a rough-vol stress regime
//! baseline: neutral tuning (1,1,1)  vs  PPO-tuned policy
//! ```

use micro::Rng;

use engine::config::{EngineConfig, Fees, MidModel};
use engine::strategy::StrategyKind;
use rl::env::{RewardCfg, TuneEnv};
use rl::mlp::{ActorCritic, Nets};
use rl::ppo::{PpoConfig, PpoTrainer};

fn load_real_calibration() -> (f64, f64) {
    // (sigma_sec, funding_8h) from the fetched real tape, if present
    let raw = [
        std::env::var("PERP_MM_DATA")
            .map(|p| format!("{p}/perp_trades_12h.json"))
            .unwrap_or_default(),
        "/home/z/my-project/perp-mm/data/deribit/perp_trades_12h.json".into(),
    ];
    for p in raw {
        if p.is_empty() {
            continue;
        }
        if let Ok(s) = std::fs::read_to_string(&p) {
            if let Some(v) = xconn::json::parse(&s).ok() {
                let trades =
                    v.get("trades").and_then(|t| t.as_arr()).map(|a| a.to_vec()).unwrap_or_default();
                // per-second buckets -> log returns -> realized vol
                let mut last_ts = 0u64;
                let mut last_px = 0.0f64;
                let mut rets: Vec<f64> = Vec::new();
                for t in &trades {
                    let ts = t.get("timestamp").and_then(|x| x.as_u64()).unwrap_or(0);
                    let px = t.get("price").and_then(|x| x.as_f64()).unwrap_or(0.0);
                    if last_ts / 1000 != ts / 1000 && last_px > 0.0 && px > 0.0 {
                        rets.push((px / last_px).ln());
                    }
                    if ts / 1000 != last_ts / 1000 {
                        last_ts = ts;
                        last_px = px;
                    }
                }
                let n = rets.len().max(1);
                let mean = rets.iter().sum::<f64>() / n as f64;
                let var = rets.iter().map(|r| (r - mean) * (r - mean)).sum::<f64>()
                    / (n - 1).max(1) as f64;
                let sigma_sec = var.sqrt() * mean_price(&trades);
                let fund = std::fs::read_to_string(
                    "/home/z/my-project/perp-mm/data/deribit/funding_history_7d.json",
                )
                .ok()
                .and_then(|s| xconn::json::parse(&s).ok())
                .and_then(|v| {
                    let pts = v.as_arr().map(|a| a.to_vec()).unwrap_or_default();
                    let n = pts.len().max(1);
                    Some(
                        pts.iter()
                            .filter_map(|p| p.get("interest_8h").and_then(|x| x.as_f64()))
                            .sum::<f64>()
                            / n as f64,
                    )
                })
                .unwrap_or(0.0001);
                println!(
                    "calibrated from REAL tape: sigma = {:.3} USD/sqrt(s) over {} 1s-returns, mean funding_8h = {:+.6}",
                    sigma_sec, n, fund
                );
                return (sigma_sec.max(1.0), fund);
            }
        }
    }
    println!("(no real data found — using defaults)");
    (6.0, 0.00001)
}

fn mean_price(trades: &[xconn::json::Value]) -> f64 {
    let prices: Vec<f64> = trades
        .iter()
        .filter_map(|t| t.get("price").and_then(|x| x.as_f64()))
        .collect();
    let n = prices.len().max(1);
    prices.iter().sum::<f64>() / n as f64
}

fn real_cfg(sigma_sec: f64, funding_8h: f64, rough: bool) -> EngineConfig {
    // The engine's native normalization (s0=100, tick 0.5, lot=1) with
    // REAL calibration inputs: log vol is scale-free (the tape's
    // 8.17 USD/sqrt(s) at $62k == 1.32e-4/sqrt(s) in log space), the
    // fee schedule enters as the real FRACTIONS of notional, funding
    // is the real 8h interest. 1 quote unit <-> $620 <-> 0.01 BTC for
    // reporting.
    let sigma_log = sigma_sec / 62000.0;
    let mut c = EngineConfig::default();
    c.mid = if rough {
        MidModel::Rough { h: 0.1, nu: 1.2, sigma0: sigma_log * 1.6, refresh_every: 128 }
    } else {
        MidModel::Gbm { sigma: sigma_log }
    };
    c.dt = 0.05;
    c.horizon = 600.0; // 10-minute episodes
    c.fees = Fees { taker: 0.00035, maker: 0.00015 }; // Deribit verified
    c.funding_interval = 28_800.0;
    c.funding_rate = funding_8h;
    c.max_inventory = 20;
    c.levels = 3;
    c.markout_adaptive = true;
    c
}

#[derive(Clone, Copy, Debug)]
struct Eval {
    mean_eq: f64,
    std_eq: f64,
    sharpe: f64,
    mean_abs_inv: f64,
    max_dd: f64,
    fills: f64,
}

fn evaluate(env: &mut TuneEnv, seeds: &[u64], mut tuned: Option<&mut ActorCritic>) -> Eval {
    let mut eqs = Vec::new();
    let mut invs = Vec::new();
    let mut dds = Vec::new();
    let mut fills = Vec::new();
    for &s in seeds {
        let st = match tuned.as_mut() {
            Some(ac) => env.run_greedy_episode(&mut **ac, s),
            None => env.run_neutral_episode(s),
        };
        eqs.push(st.final_equity);
        invs.push(st.mean_inventory);
        dds.push(st.max_drawdown);
        fills.push(st.fills as f64);
    }
    let n = eqs.len().max(1) as f64;
    let mean = eqs.iter().sum::<f64>() / n;
    let std =
        (eqs.iter().map(|e| (e - mean) * (e - mean)).sum::<f64>() / (n - 1.0).max(1.0)).sqrt();
    Eval {
        mean_eq: mean,
        std_eq: std,
        sharpe: if std > 1e-9 { mean / std } else { 0.0 },
        mean_abs_inv: invs.iter().sum::<f64>() / n,
        max_dd: dds.iter().cloned().fold(0.0f64, f64::max),
        fills: fills.iter().sum::<f64>() / n,
    }
}

fn main() {
    let (sigma_sec, funding_8h) = load_real_calibration();
    let kind = StrategyKind::MultiLevel; // the flagship ladder strategy

    // ---- training env: the ROUGH-vol regime (vol clustering — the
    // harder distribution; arXiv:2508.16589's robustness lesson: train
    // where it's hardest, evaluate everywhere) ----
    let mut env = TuneEnv::new(real_cfg(sigma_sec, funding_8h, true), kind, 12_000, 120);
    env.sigma_ref = sigma_sec / 62000.0;
    env.reward = RewardCfg { zeta: 0.35, eta: 0.5 };

    let mut rng = Rng::new(20261120);
    let ac = ActorCritic::new(Nets { obs: 8, hidden: 32, actions: 7 }, &mut rng);
    let cfg = PpoConfig {
        lr: 5.0e-4,
        clip: 0.2,
        ent_coef: 0.005,
        vf_coef: 0.5,
        gamma: 0.99,
        lambda: 0.95,
        epochs: 3,
        minibatch: 64,
        max_grad_norm: 0.5,
        max_ep_steps: 200,
        ..Default::default()
    };
    let mut trainer = PpoTrainer::new(ac, cfg);
    let iterations = 60;
    let episodes = 10;
    println!(
        "\nPPO training: {} iters x {} episodes ({} venue steps/episode), action = spread/skew/size multipliers\n",
        iterations, episodes, 12_000
    );
    let stats = trainer.train(&mut env, &mut rng, iterations, episodes);
    let mut csv = String::from("iter,mean_return,std_return,entropy,clip_frac\n");
    for s in &stats {
        if s.iteration % 5 == 0 || s.iteration == iterations - 1 {
            println!(
                "iter {:>3}  mean return {:>8.2} ± {:6.2}   entropy {:.3}  clip {:.3}",
                s.iteration, s.mean_return, s.std_return, s.mean_entropy, s.clip_frac
            );
        }
        csv.push_str(&format!(
            "{},{:.4},{:.4},{:.4},{:.4}\n",
            s.iteration, s.mean_return, s.std_return, s.mean_entropy, s.clip_frac
        ));
    }
    std::fs::create_dir_all("data/backtest").ok();
    std::fs::write("data/backtest/rl_training.csv", csv).ok();

    // ---- held-out evaluation: neutral vs PPO-tuned ----
    let seeds: Vec<u64> = (5000..5030).map(|i| (i as u64) * 2654435761).collect();
    println!("\n=== held-out evaluation (30 seeds, real-calibrated venue) ===");
    let mut env_eval = TuneEnv::new(real_cfg(sigma_sec, funding_8h, false), kind, 12_000, 120);
    env_eval.sigma_ref = sigma_sec / 62000.0;
    env_eval.reward = RewardCfg { zeta: 0.35, eta: 0.5 };
    let base = evaluate(&mut env_eval, &seeds, None);
    println!(
        "baseline (neutral 1,1,1): equity {:.2} ± {:.2}  sharpe {:+.3}  |I| {:.2}  maxDD {:.2}  fills {:.0}",
        base.mean_eq, base.std_eq, base.sharpe, base.mean_abs_inv, base.max_dd, base.fills
    );
    let mut ac = trainer.ac;
    let tuned = evaluate(&mut env_eval, &seeds, Some(&mut ac));
    println!(
        "PPO-tuned                : equity {:.2} ± {:.2}  sharpe {:+.3}  |I| {:.2}  maxDD {:.2}  fills {:.0}",
        tuned.mean_eq, tuned.std_eq, tuned.sharpe, tuned.mean_abs_inv, tuned.max_dd, tuned.fills
    );

    // ---- regime robustness: rough-vol stress (out-of-distribution) ----
    println!("\n=== TRAINING regime held-out (rough-vol, 15 seeds) ===");
    let stress_seeds: Vec<u64> = (7000..7015).map(|i| (i as u64) * 40503).collect();
    let mut env_stress =
        TuneEnv::new(real_cfg(sigma_sec * 1.6, funding_8h, true), kind, 12_000, 120);
    env_stress.sigma_ref = sigma_sec * 1.6 / 62000.0;
    env_stress.reward = RewardCfg { zeta: 0.35, eta: 0.5 };
    let base_s = evaluate(&mut env_stress, &stress_seeds, None);
    let tuned_s = evaluate(&mut env_stress, &stress_seeds, Some(&mut ac));
    println!(
        "baseline: equity {:.2} ± {:.2}  sharpe {:+.3}  |I| {:.2}  maxDD {:.2}",
        base_s.mean_eq, base_s.std_eq, base_s.sharpe, base_s.mean_abs_inv, base_s.max_dd
    );
    println!(
        "PPO-tuned: equity {:.2} ± {:.2}  sharpe {:+.3}  |I| {:.2}  maxDD {:.2}",
        tuned_s.mean_eq, tuned_s.std_eq, tuned_s.sharpe, tuned_s.mean_abs_inv, tuned_s.max_dd
    );

    // ---- rebate-fee venue economics (Derive top institutional tier:
    // maker -0.005% rebate; where passive quoting is profitable) ----
    println!("\n=== rebate-venue evaluation (maker -0.005%, 15 seeds) ===");
    let mut cfg_r = real_cfg(sigma_sec, funding_8h, false);
    cfg_r.fees = Fees { taker: 0.00035, maker: -0.00005 };
    let mut env_rebate = TuneEnv::new(cfg_r, kind, 12_000, 120);
    env_rebate.sigma_ref = sigma_sec / 62000.0;
    env_rebate.reward = RewardCfg { zeta: 0.35, eta: 0.5 };
    let rebate_seeds: Vec<u64> = (9000..9015).map(|i| (i as u64) * 70111).collect();
    let base_r = evaluate(&mut env_rebate, &rebate_seeds, None);
    let tuned_r = evaluate(&mut env_rebate, &rebate_seeds, Some(&mut ac));
    println!(
        "baseline: equity {:.2} ± {:.2}  sharpe {:+.3}  |I| {:.2}  maxDD {:.2}",
        base_r.mean_eq, base_r.std_eq, base_r.sharpe, base_r.mean_abs_inv, base_r.max_dd
    );
    println!(
        "PPO-tuned: equity {:.2} ± {:.2}  sharpe {:+.3}  |I| {:.2}  maxDD {:.2}",
        tuned_r.mean_eq, tuned_r.std_eq, tuned_r.sharpe, tuned_r.mean_abs_inv, tuned_r.max_dd
    );

    // ---- what the policy learned (action distribution by state) ----
    println!("\n=== learned policy probes (spread/skew/size response) ===");
    let probes = [
        ("calm market, flat  ", &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0][..]),
        ("vol doubled        ", &[2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0][..]),
        ("long inventory     ", &[0.0, 0.0, 0.8, 0.0, 0.0, 0.0, 0.0, 0.5][..]),
        ("buy pressure (imb) ", &[0.0, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5][..]),
        ("jump flag + vol    ", &[2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.3][..]),
    ];
    let names = ["keep", "widen", "tighten", "skew+", "skew-", "size+", "size-"];
    for (name, obs) in probes {
        let f = ac.forward(obs);
        let arg = f
            .probs
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i)
            .unwrap_or(0);
        let top: Vec<String> =
            f.probs.iter().enumerate().map(|(i, p)| format!("{}={:.2}", names[i], p)).collect();
        println!("  {name} -> argmax: {}  [{}]", names[arg], top.join(" "));
    }
    std::fs::write(
        "data/backtest/rl_eval.csv",
        format!(
            "policy,mean_equity,std_equity,sharpe,mean_abs_inv,max_dd,fills\nbaseline,{:.4},{:.4},{:.4},{:.4},{:.4},{:.1}\ntuned,{:.4},{:.4},{:.4},{:.4},{:.4},{:.1}\nbaseline_stress,{:.4},{:.4},{:.4},{:.4},{:.4},{:.1}\ntuned_stress,{:.4},{:.4},{:.4},{:.4},{:.4},{:.1}\nbaseline_rebate,{:.4},{:.4},{:.4},{:.4},{:.4},{:.1}\ntuned_rebate,{:.4},{:.4},{:.4},{:.4},{:.4},{:.1}\n",
            base.mean_eq, base.std_eq, base.sharpe, base.mean_abs_inv, base.max_dd, base.fills,
            tuned.mean_eq, tuned.std_eq, tuned.sharpe, tuned.mean_abs_inv, tuned.max_dd, tuned.fills,
            base_s.mean_eq, base_s.std_eq, base_s.sharpe, base_s.mean_abs_inv, base_s.max_dd, base_s.fills,
            tuned_s.mean_eq, tuned_s.std_eq, tuned_s.sharpe, tuned_s.mean_abs_inv, tuned_s.max_dd, tuned_s.fills,
            base_r.mean_eq, base_r.std_eq, base_r.sharpe, base_r.mean_abs_inv, base_r.max_dd, base_r.fills,
            tuned_r.mean_eq, tuned_r.std_eq, tuned_r.sharpe, tuned_r.mean_abs_inv, tuned_r.max_dd, tuned_r.fills,
        ),
    )
    .ok();
    println!("\noutputs: data/backtest/rl_training.csv, rl_eval.csv");
}
