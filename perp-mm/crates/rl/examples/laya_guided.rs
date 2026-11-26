//! Laya-guided RL — the System-1 decision model wired into PPO, and
//! the four-way comparison the stack is built to win:
//!
//! ```text
//!   neutral (1,1,1)  vs  Laya-only (System-1 action prior)
//!   vs  vanilla PPO  vs  Laya-guided PPO
//! ```
//!
//! Training venue is calibrated to REAL Deribit BTC-PERPETUAL data
//! (same calibration as `train_mm`). The guided agent:
//!
//! - sees the 7 System-1 features appended to its observation
//!   (regime probs, widen gate, toxicity, inventory pressure),
//! - pays `β·conf` for contradicting the System-1's action prior,
//! - distills every realized transition back into the Laya heads
//!   while training (the System-1 keeps sharpening alongside the
//!   policy).
//!
//! Outputs: `data/backtest/laya_rl.csv` (per-iteration learning curves
//! for vanilla vs guided), `data/laya/heads.bin` (the trained Laya
//! checkpoint).

use micro::Rng;

use engine::config::{EngineConfig, Fees, MidModel};
use engine::strategy::StrategyKind;
use laya::MarketState;
use rl::env::{Env, RewardCfg, TuneEnv};
use rl::guided::{GuidedCfg, LayaGuidedEnv};
use rl::mlp::{ActorCritic, Nets};
use rl::ppo::{PpoConfig, PpoTrainer};

fn load_real_calibration() -> (f64, f64) {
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
                let prices: Vec<f64> = trades
                    .iter()
                    .filter_map(|t| t.get("price").and_then(|x| x.as_f64()))
                    .collect();
                let mp = prices.iter().sum::<f64>() / prices.len().max(1) as f64;
                let sigma_sec = var.sqrt() * mp;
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

fn real_cfg(sigma_sec: f64, funding_8h: f64, rough: bool) -> EngineConfig {
    let sigma_log = sigma_sec / 62000.0;
    let mut c = EngineConfig::default();
    c.mid = if rough {
        MidModel::Rough { h: 0.1, nu: 1.2, sigma0: sigma_log * 1.6, refresh_every: 128 }
    } else {
        MidModel::Gbm { sigma: sigma_log }
    };
    c.dt = 0.05;
    c.horizon = 600.0;
    c.fees = Fees { taker: 0.00035, maker: 0.00015 };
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

fn eval_inner(env: &mut TuneEnv, seeds: &[u64], mut tuned: Option<&mut ActorCritic>) -> Eval {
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
    summarize(eqs, invs, dds, fills)
}

/// Greedy episodes THROUGH the guided env (15-dim obs, System-1 live;
/// β=0 and distillation off at eval — the policy is what's graded).
fn eval_guided(
    env: &mut LayaGuidedEnv<TuneEnv>,
    seeds: &[u64],
    ac: &mut ActorCritic,
) -> Eval {
    let mut eqs = Vec::new();
    let mut invs = Vec::new();
    let mut dds = Vec::new();
    let mut fills = Vec::new();
    for &s in seeds {
        let mut rng = Rng::new(s ^ 0xA5A5_5A5A);
        let mut obs = env.reset(&mut rng);
        loop {
            let _ = ac.forward(&obs);
            let action = ac.argmax();
            let (nobs, _r, done) = env.step(action, &mut rng);
            obs = nobs;
            if done {
                break;
            }
        }
        let st = env.inner.stats.clone();
        eqs.push(st.final_equity);
        invs.push(st.mean_inventory);
        dds.push(st.max_drawdown);
        fills.push(st.fills as f64);
    }
    summarize(eqs, invs, dds, fills)
}

/// Pure System-1 policy: do what Laya says, every decision.
fn eval_laya_only(env: &mut LayaGuidedEnv<TuneEnv>, seeds: &[u64]) -> Eval {
    let mut eqs = Vec::new();
    let mut invs = Vec::new();
    let mut dds = Vec::new();
    let mut fills = Vec::new();
    for &s in seeds {
        let mut rng = Rng::new(s ^ 0xA5A5_5A5A);
        let _obs = env.reset(&mut rng);
        loop {
            let action = env.current().map(|o| o.action).unwrap_or(0);
            let (_nobs, _r, done) = env.step(action, &mut rng);
            if done {
                break;
            }
        }
        let st = env.inner.stats.clone();
        eqs.push(st.final_equity);
        invs.push(st.mean_inventory);
        dds.push(st.max_drawdown);
        fills.push(st.fills as f64);
    }
    summarize(eqs, invs, dds, fills)
}

fn summarize(eqs: Vec<f64>, invs: Vec<f64>, dds: Vec<f64>, fills: Vec<f64>) -> Eval {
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
    let kind = StrategyKind::MultiLevel;
    let iters = 45;
    let episodes = 8;

    // ---------- vanilla PPO (8-dim obs, stock env) ----------
    let mut env_plain = TuneEnv::new(real_cfg(sigma_sec, funding_8h, true), kind, 6_000, 60);
    env_plain.sigma_ref = sigma_sec / 62000.0;
    env_plain.reward = RewardCfg { zeta: 0.35, eta: 0.5 };
    let mut rng = Rng::new(2026_1122);
    let ac_plain = ActorCritic::new(Nets { obs: 8, hidden: 32, actions: 7 }, &mut rng);
    let cfg = PpoConfig {
        lr: 5.0e-4,
        ent_coef: 0.005,
        epochs: 3,
        minibatch: 64,
        max_ep_steps: 200,
        ..Default::default()
    };
    let mut tr_plain = PpoTrainer::new(ac_plain, cfg);
    println!(
        "\nvanilla PPO: {} iters x {} episodes (6,000 venue steps/episode)",
        iters, episodes
    );
    let s_plain = tr_plain.train(&mut env_plain, &mut rng, iters, episodes);

    // ---------- Laya-guided PPO (15-dim obs + prior shaping + distillation) ----------
    let mut env_guided = LayaGuidedEnv::new(
        TuneEnv::new(real_cfg(sigma_sec, funding_8h, true), kind, 6_000, 60),
        GuidedCfg { beta: 0.15, distill: true, seed: 2026_1122 },
    );
    env_guided.inner.sigma_ref = sigma_sec / 62000.0;
    env_guided.inner.reward = RewardCfg { zeta: 0.35, eta: 0.5 };
    let mut rng2 = Rng::new(2026_1122); // same seed family -> same episode distribution
    let ac_guided = ActorCritic::new(Nets { obs: 15, hidden: 32, actions: 7 }, &mut rng2);
    let mut tr_guided = PpoTrainer::new(ac_guided, cfg);
    println!("Laya-guided PPO: same budget + System-1 prior (β=0.15) + outcome distillation\n");
    let s_guided = tr_guided.train(&mut env_guided, &mut rng2, iters, episodes);

    // ---------- learning curves ----------
    let mut csv = String::from("iter,vanilla_return,guided_return,guided_distill_loss\n");
    println!("{:>4} {:>12} {:>12} {:>10}", "iter", "vanilla", "guided", "laya-loss");
    for (i, (a, b)) in s_plain.iter().zip(s_guided.iter()).enumerate() {
        csv.push_str(&format!(
            "{},{:.4},{:.4},{:.4}\n",
            i, a.mean_return, b.mean_return, env_guided.stats.distill_loss_ema
        ));
        if i % 5 == 0 || i == iters - 1 {
            println!(
                "{:>4} {:>12.2} {:>12.2} {:>10.3}",
                i, a.mean_return, b.mean_return, env_guided.stats.distill_loss_ema
            );
        }
    }
    std::fs::create_dir_all("data/backtest").ok();
    std::fs::write("data/backtest/laya_rl.csv", csv).ok();

    // ---------- held-out evaluation: the four-way ----------
    let seeds: Vec<u64> = (5000..5020).map(|i| (i as u64) * 2654435761).collect();
    println!("\n=== held-out evaluation (20 seeds, real-calibrated venue) ===");
    let mut env_eval = TuneEnv::new(real_cfg(sigma_sec, funding_8h, false), kind, 12_000, 120);
    env_eval.sigma_ref = sigma_sec / 62000.0;
    env_eval.reward = RewardCfg { zeta: 0.35, eta: 0.5 };
    let neutral = eval_inner(&mut env_eval, &seeds, None);
    println!(
        "neutral (1,1,1)     : equity {:>8.2} ± {:6.2}  sharpe {:+.3}  |I| {:.2}  maxDD {:.2}",
        neutral.mean_eq, neutral.std_eq, neutral.sharpe, neutral.mean_abs_inv, neutral.max_dd
    );

    // Laya-only (System-1 prior as THE policy) — through a guided env
    // with β=0, distill off
    let mut env_laya = LayaGuidedEnv::new(
        TuneEnv::new(real_cfg(sigma_sec, funding_8h, false), kind, 12_000, 120),
        GuidedCfg { beta: 0.0, distill: false, seed: 2026_1122 },
    );
    env_laya.inner.sigma_ref = sigma_sec / 62000.0;
    env_laya.inner.reward = RewardCfg { zeta: 0.35, eta: 0.5 };
    let laya_only = eval_laya_only(&mut env_laya, &seeds);
    println!(
        "Laya-only (System-1): equity {:>8.2} ± {:6.2}  sharpe {:+.3}  |I| {:.2}  maxDD {:.2}",
        laya_only.mean_eq, laya_only.std_eq, laya_only.sharpe, laya_only.mean_abs_inv, laya_only.max_dd
    );

    // vanilla PPO
    let mut ac_plain = tr_plain.ac;
    let vanilla = eval_inner(&mut env_eval, &seeds, Some(&mut ac_plain));
    println!(
        "vanilla PPO         : equity {:>8.2} ± {:6.2}  sharpe {:+.3}  |I| {:.2}  maxDD {:.2}",
        vanilla.mean_eq, vanilla.std_eq, vanilla.sharpe, vanilla.mean_abs_inv, vanilla.max_dd
    );

    // Laya-guided PPO (β=0 at eval: grade the POLICY, not the shaping)
    let mut env_geval = LayaGuidedEnv::new(
        TuneEnv::new(real_cfg(sigma_sec, funding_8h, false), kind, 12_000, 120),
        GuidedCfg { beta: 0.0, distill: false, seed: 2026_1122 },
    );
    env_geval.inner.sigma_ref = sigma_sec / 62000.0;
    env_geval.inner.reward = RewardCfg { zeta: 0.35, eta: 0.5 };
    // transfer the TRAINED advisor from the training env
    let bytes = env_guided.advisor.laya.save_bytes();
    env_geval.advisor.laya.load_bytes(&bytes).ok();
    let mut ac_guided = tr_guided.ac;
    let guided = eval_guided(&mut env_geval, &seeds, &mut ac_guided);
    println!(
        "Laya-guided PPO     : equity {:>8.2} ± {:6.2}  sharpe {:+.3}  |I| {:.2}  maxDD {:.2}",
        guided.mean_eq, guided.std_eq, guided.sharpe, guided.mean_abs_inv, guided.max_dd
    );

    // ---------- what the System-1 learned ----------
    println!("\n=== the System-1's standing decisions (sample states) ===");
    let probes: Vec<(&str, Vec<f64>)> = vec![
        ("calm flat".into(), vec![0.0, 0.0, 0.0, 0.4, 0.0, 0.0, 0.0, 0.5]),
        ("vol regime ×2".into(), vec![2.0, 0.0, 0.0, 0.4, 0.0, 0.0, 0.0, 0.5]),
        ("long inventory".into(), vec![0.0, 0.0, 0.8, 0.4, 0.0, 0.0, 0.0, 0.5]),
        ("buy pressure".into(), vec![0.0, 0.8, 0.0, 0.4, 0.5, 0.3, 0.0, 0.5]),
        ("jump + vol".into(), vec![2.0, 0.0, 0.0, 0.4, 1.0, 0.0, 1.0, 0.3]),
    ];
    for (name, obs) in &probes {
        let st = MarketState::from_obs(obs, "deribit", "BTC-PERPETUAL");
        let out = env_guided.advisor.decide(&st);
        let lines = env_guided.advisor.describe(&st, &out);
        println!("  [{name}]");
        for l in lines {
            println!("    {l}");
        }
    }

    // ---------- Laya engine stats ----------
    let ls = &env_guided.advisor.laya.stats;
    println!(
        "\nLaya engine: {} decisions, mean single-pass latency {:.1} µs (max {:.1}), {} learn steps",
        ls.decisions,
        ls.mean_latency_us,
        ls.max_latency_us,
        ls.learn_steps
    );
    let qs = env_guided.advisor.laya.questions();
    for (i, q) in qs.iter().enumerate() {
        let c = &env_guided.advisor.laya.calib[i];
        println!(
            "  {:<13} τ={:.2}  acc {:.2}  ECE {:.3}",
            q.id,
            c.tau,
            c.accuracy(),
            c.ece()
        );
    }
    println!(
        "guided training stats: disagreement rate {:.1}%, distill loss EMA {:.3}",
        100.0 * env_guided.stats.disagreement_rate(),
        env_guided.stats.distill_loss_ema
    );

    // ---------- checkpoint ----------
    std::fs::create_dir_all("data/laya").ok();
    std::fs::write("data/laya/heads.bin", bytes).ok();
    std::fs::write(
        "data/laya/guided_eval.csv",
        format!(
            "policy,mean_equity,std_equity,sharpe,mean_abs_inv,max_dd\nneutral,{:.4},{:.4},{:.4},{:.4},{:.4}\nlaya_only,{:.4},{:.4},{:.4},{:.4},{:.4}\nvanilla_ppo,{:.4},{:.4},{:.4},{:.4},{:.4}\nlaya_guided_ppo,{:.4},{:.4},{:.4},{:.4},{:.4}\n",
            neutral.mean_eq, neutral.std_eq, neutral.sharpe, neutral.mean_abs_inv, neutral.max_dd,
            laya_only.mean_eq, laya_only.std_eq, laya_only.sharpe, laya_only.mean_abs_inv, laya_only.max_dd,
            vanilla.mean_eq, vanilla.std_eq, vanilla.sharpe, vanilla.mean_abs_inv, vanilla.max_dd,
            guided.mean_eq, guided.std_eq, guided.sharpe, guided.mean_abs_inv, guided.max_dd,
        ),
    )
    .ok();
    println!("\noutputs: data/backtest/laya_rl.csv, data/laya/heads.bin, data/laya/guided_eval.csv");
}
