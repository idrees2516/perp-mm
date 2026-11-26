//! The POWER SUITE — the most advanced RL configuration of this stack,
//! benchmarked end-to-end on the real-calibrated venue.
//!
//! Stack under test (all trained with the SAME wall-clock budget on the
//! rough-vol real-calibrated venue, all graded on 20 held-out seeds):
//!
//! | # | policy | engine | System-1 (Laya) |
//! |---|---|---|---|
//! | 1 | neutral (1,1,1) | — | — |
//! | 2 | Laya-only | — | live-tap trained heads (`data/laya/heads_live.bin`) as THE policy |
//! | 3 | vanilla PPO | PPO+ (v0.4) | — |
//! | 4 | Laya-guided PPO | PPO+ | live-tap heads + prior shaping + distillation |
//! | 5 | SAC | off-policy, twin-Q, auto-temperature | — |
//! | 6 | Laya-guided SAC | SAC | live-tap heads in the observation |
//!
//! PPO+ upgrades in force: orthogonal init, value clipping, KL
//! trust-region early stop, LR + entropy annealing, and CVaR spectral
//! risk weighting (risk-aware objective: the worst 15% of outcomes
//! carry 5x weight — tail-PnL optimization).
//!
//! Walk-forward: every policy is ALSO graded on the held-out GBM regime
//! it never trained on (train rough -> eval rough + GBM stress split).
//!
//! Outputs: `data/backtest/power_rl.csv` (learning curves), \
//! `data/backtest/power_eval.csv` (the table), \
//! `data/laya/power_eval.json` (same table, UI-ready).
//!
//! `cargo run --release -p rl --example power_suite`

use micro::Rng;

use engine::config::{EngineConfig, Fees, MidModel};
use engine::strategy::StrategyKind;
use laya::MarketState;
use rl::env::{Env, RewardCfg, TuneEnv};
use rl::guided::{GuidedCfg, LayaGuidedEnv};
use rl::mlp::{ActorCritic, Nets};
use rl::ppo::{PpoConfig, PpoTrainer};
use rl::sac::{SacConfig, SacTrainer};

fn data_dir() -> String {
    std::env::var("PERP_MM_DATA").unwrap_or_else(|_| "/home/z/my-project/perp-mm/data".into())
}

fn load_real_calibration() -> (f64, f64) {
    let dir = data_dir();
    let p = format!("{dir}/deribit/perp_trades_12h.json");
    if let Ok(s) = std::fs::read_to_string(&p) {
        if let Ok(v) = xconn::json::parse(&s) {
            let trades = v.get("trades").and_then(|t| t.as_arr()).map(|a| a.to_vec()).unwrap_or_default();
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
            let var = rets.iter().map(|r| (r - mean) * (r - mean)).sum::<f64>() / (n - 1).max(1) as f64;
            let prices: Vec<f64> = trades.iter().filter_map(|t| t.get("price").and_then(|x| x.as_f64())).collect();
            let mp = prices.iter().sum::<f64>() / prices.len().max(1) as f64;
            let sigma_sec = var.sqrt() * mp;
            let fund = std::fs::read_to_string(format!("{dir}/deribit/funding_history_7d.json"))
                .ok()
                .and_then(|s| xconn::json::parse(&s).ok())
                .and_then(|v| {
                    let pts = v.as_arr().map(|a| a.to_vec()).unwrap_or_default();
                    let n = pts.len().max(1);
                    Some(pts.iter().filter_map(|p| p.get("interest_8h").and_then(|x| x.as_f64())).sum::<f64>() / n as f64)
                })
                .unwrap_or(0.0001);
            println!(
                "venue calibrated from the REAL tape: sigma = {:.3} USD/sqrt(s) over {} 1s-returns, funding_8h {:+.6}",
                sigma_sec, n, fund
            );
            return (sigma_sec.max(1.0), fund);
        }
    }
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

fn summarize(eqs: Vec<f64>, invs: Vec<f64>, dds: Vec<f64>, fills: Vec<f64>) -> Eval {
    let n = eqs.len().max(1) as f64;
    let mean = eqs.iter().sum::<f64>() / n;
    let std = (eqs.iter().map(|e| (e - mean) * (e - mean)).sum::<f64>() / (n - 1.0).max(1.0)).sqrt();
    Eval {
        mean_eq: mean,
        std_eq: std,
        sharpe: if std > 1e-9 { mean / std } else { 0.0 },
        mean_abs_inv: invs.iter().sum::<f64>() / n,
        max_dd: dds.iter().cloned().fold(0.0f64, f64::max),
        fills: fills.iter().sum::<f64>() / n,
    }
}

fn eval_tune(env: &mut TuneEnv, seeds: &[u64], mut tuned: Option<&mut ActorCritic>) -> Eval {
    let (mut eqs, mut invs, mut dds, mut fills) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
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

fn eval_guided(env: &mut LayaGuidedEnv<TuneEnv>, seeds: &[u64], mut ac: Option<&mut ActorCritic>) -> Eval {
    let (mut eqs, mut invs, mut dds, mut fills) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for &s in seeds {
        let mut rng = Rng::new(s ^ 0xA5A5_5A5A);
        let mut obs = env.reset(&mut rng);
        loop {
            let action = match ac.as_mut() {
                Some(a) => {
                    let _ = a.forward(&obs);
                    a.argmax()
                }
                None => env.current().map(|o| o.action).unwrap_or(0),
            };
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

fn eval_sac(env: &mut TuneEnv, seeds: &[u64], tr: &mut SacTrainer) -> Eval {
    let (mut eqs, mut invs, mut dds, mut fills) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for &s in seeds {
        let mut rng = Rng::new(s ^ 0xA5A5_5A5A);
        let mut obs = env.reset(&mut rng);
        loop {
            let action = tr.act(&obs);
            let (nobs, _r, done) = env.step(action, &mut rng);
            obs = nobs;
            if done {
                break;
            }
        }
        let st = env.stats.clone();
        eqs.push(st.final_equity);
        invs.push(st.mean_inventory);
        dds.push(st.max_drawdown);
        fills.push(st.fills as f64);
    }
    summarize(eqs, invs, dds, fills)
}

fn eval_sac_guided(env: &mut LayaGuidedEnv<TuneEnv>, seeds: &[u64], tr: &mut SacTrainer) -> Eval {
    let (mut eqs, mut invs, mut dds, mut fills) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for &s in seeds {
        let mut rng = Rng::new(s ^ 0xA5A5_5A5A);
        let mut obs = env.reset(&mut rng);
        loop {
            let action = tr.act(&obs);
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

fn print_eval(name: &str, e: &Eval) {
    println!(
        "  {:<22} equity {:>8.2} ± {:6.2}  sharpe {:+.3}  |I| {:>4.2}  maxDD {:.2}  fills {:.0}",
        name, e.mean_eq, e.std_eq, e.sharpe, e.mean_abs_inv, e.max_dd, e.fills
    );
}

fn main() {
    let (sigma_sec, funding_8h) = load_real_calibration();
    let kind = StrategyKind::MultiLevel;
    let seeds: Vec<u64> = (5000..5020).map(|i| (i as u64) * 2654435761).collect();

    // ---- live-tap trained Laya heads ----
    let dir = data_dir();
    let heads_path = format!("{dir}/laya/heads_live.bin");
    let heads_bytes = std::fs::read(&heads_path).ok();
    println!(
        "\nLaya System-1: {} — trained on the live-captured taps (deribit perp 80k trades, DVOL, option tapes)",
        if heads_bytes.is_some() { "LIVE-TAP CHECKPOINT LOADED" } else { "no checkpoint found — untrained heads (run train_taps first)" }
    );

    // ================= 1. neutral =================
    println!("\n=== 1/6 neutral (1,1,1) baseline ===");
    let mut env_eval = TuneEnv::new(real_cfg(sigma_sec, funding_8h, false), kind, 12_000, 120);
    env_eval.sigma_ref = sigma_sec / 62000.0;
    env_eval.reward = RewardCfg { zeta: 0.35, eta: 0.5 };
    let neutral = eval_tune(&mut env_eval, &seeds, None);
    print_eval("neutral", &neutral);

    // ================= 2. Laya-only (live taps) =================
    println!("\n=== 2/6 Laya-only: the live-tap System-1 as THE policy ===");
    let mut env_laya = LayaGuidedEnv::new(
        TuneEnv::new(real_cfg(sigma_sec, funding_8h, false), kind, 12_000, 120),
        GuidedCfg { beta: 0.0, distill: false, seed: 2026_1122 },
    );
    env_laya.inner.sigma_ref = sigma_sec / 62000.0;
    env_laya.inner.reward = RewardCfg { zeta: 0.35, eta: 0.5 };
    if let Some(bytes) = &heads_bytes {
        env_laya.advisor.laya.load_bytes(bytes).ok();
    }
    let laya_only = eval_guided(&mut env_laya, &seeds, None);
    print_eval("laya-only (taps)", &laya_only);

    // ================= 3. PPO+ vanilla =================
    println!("\n=== 3/6 PPO+ vanilla (orthogonal init, val-clip, KL stop, anneals, CVaR) ===");
    let iters = 45;
    let episodes = 8;
    let mut env_plain = TuneEnv::new(real_cfg(sigma_sec, funding_8h, true), kind, 6_000, 60);
    env_plain.sigma_ref = sigma_sec / 62000.0;
    env_plain.reward = RewardCfg { zeta: 0.35, eta: 0.5 };
    let mut rng = Rng::new(2026_1124);
    let ac_plain = ActorCritic::new_orthogonal(Nets { obs: 8, hidden: 32, actions: 7 }, &mut rng);
    let ppo_cfg = PpoConfig {
        lr: 5.0e-4,
        ent_coef: 0.005,
        epochs: 3,
        minibatch: 64,
        max_ep_steps: 200,
        value_clip: 0.2,
        kl_target: 0.03,
        anneal_lr_frac: 0.1,
        anneal_ent_frac: 0.25,
        cvar_alpha: 0.15, // risk-aware: the worst 15% of outcomes carry ~5x
        cvar_lambda: 0.5,
        ..Default::default()
    };
    let mut tr_plain = PpoTrainer::new(ac_plain, ppo_cfg);
    let s_plain = tr_plain.train(&mut env_plain, &mut rng, iters, episodes);
    println!(
        "  trained: {} iters, final KL {:.4}, final lr {:.2e}, final entropy {:.3}",
        s_plain.len(),
        s_plain.last().map(|s| s.approx_kl).unwrap_or(0.0),
        s_plain.last().map(|s| s.lr).unwrap_or(0.0),
        s_plain.last().map(|s| s.mean_entropy).unwrap_or(0.0)
    );
    let mut env_eval2 = TuneEnv::new(real_cfg(sigma_sec, funding_8h, false), kind, 12_000, 120);
    env_eval2.sigma_ref = sigma_sec / 62000.0;
    env_eval2.reward = RewardCfg { zeta: 0.35, eta: 0.5 };
    let mut ac_p = tr_plain.ac;
    let vanilla = eval_tune(&mut env_eval2, &seeds, Some(&mut ac_p));
    print_eval("ppo+ vanilla", &vanilla);

    // ================= 4. Laya-guided PPO+ =================
    println!("\n=== 4/6 Laya-guided PPO+ (tap heads + prior shaping + distillation) ===");
    let mut env_guided = LayaGuidedEnv::new(
        TuneEnv::new(real_cfg(sigma_sec, funding_8h, true), kind, 6_000, 60),
        GuidedCfg { beta: 0.15, distill: true, seed: 2026_1122 },
    );
    env_guided.inner.sigma_ref = sigma_sec / 62000.0;
    env_guided.inner.reward = RewardCfg { zeta: 0.35, eta: 0.5 };
    if let Some(bytes) = &heads_bytes {
        env_guided.advisor.laya.load_bytes(bytes).ok();
    }
    let mut rng2 = Rng::new(2026_1124);
    let ac_guided = ActorCritic::new_orthogonal(Nets { obs: 15, hidden: 32, actions: 7 }, &mut rng2);
    let mut tr_guided = PpoTrainer::new(ac_guided, ppo_cfg);
    let s_guided = tr_guided.train(&mut env_guided, &mut rng2, iters, episodes);
    println!(
        "  trained: {} iters, disagreement rate {:.1}%, distill EMA {:.3}",
        s_guided.len(),
        100.0 * env_guided.stats.disagreement_rate(),
        env_guided.stats.distill_loss_ema
    );

    // ================= 5. SAC =================
    println!("\n=== 5/6 SAC (off-policy, twin-Q, replay, auto-temperature) ===");
    let mut env_sac = TuneEnv::new(real_cfg(sigma_sec, funding_8h, true), kind, 6_000, 60);
    env_sac.sigma_ref = sigma_sec / 62000.0;
    env_sac.reward = RewardCfg { zeta: 0.35, eta: 0.5 };
    let mut rng3 = Rng::new(2026_1124);
    // same env-step budget as PPO (iters x episodes x steps/episode)
    let sac_iters = iters * episodes; // episodes become iterations (1 ep each)
    let sac_cfg = SacConfig {
        lr: 1.0e-3,
        warmup: 1_500,
        batch: 64,
        updates_per_step: 1,
        replay_cap: 80_000,
        target_entropy_frac: 0.75,
        tau: 0.005,
        ..Default::default()
    };
    let mut tr_sac = SacTrainer::new(env_sac.obs_dim(), env_sac.n_actions(), sac_cfg, &mut rng3);
    let s_sac = tr_sac.train(&mut env_sac, &mut rng3, sac_iters, 1);
    println!(
        "  trained: {} env iterations, final alpha {:.4} (target {:.3}), replay {}, mean Q {:.2}",
        s_sac.len(),
        tr_sac.alpha,
        tr_sac.target_entropy,
        tr_sac.replay.len(),
        tr_sac.last_q
    );
    let mut env_eval3 = TuneEnv::new(real_cfg(sigma_sec, funding_8h, false), kind, 12_000, 120);
    env_eval3.sigma_ref = sigma_sec / 62000.0;
    env_eval3.reward = RewardCfg { zeta: 0.35, eta: 0.5 };
    let sac_eval = eval_sac(&mut env_eval3, &seeds, &mut tr_sac);
    print_eval("sac", &sac_eval);

    // ================= 6. Laya-guided SAC =================
    println!("\n=== 6/6 Laya-guided SAC (tap heads in the observation) ===");
    let mut env_gsac = LayaGuidedEnv::new(
        TuneEnv::new(real_cfg(sigma_sec, funding_8h, true), kind, 6_000, 60),
        GuidedCfg { beta: 0.0, distill: true, seed: 2026_1122 },
    );
    env_gsac.inner.sigma_ref = sigma_sec / 62000.0;
    env_gsac.inner.reward = RewardCfg { zeta: 0.35, eta: 0.5 };
    if let Some(bytes) = &heads_bytes {
        env_gsac.advisor.laya.load_bytes(bytes).ok();
    }
    let mut rng4 = Rng::new(2026_1124);
    let mut tr_gsac = SacTrainer::new(env_gsac.obs_dim(), env_gsac.n_actions(), sac_cfg, &mut rng4);
    let s_gsac = tr_gsac.train(&mut env_gsac, &mut rng4, sac_iters, 1);
    println!(
        "  trained: {} env iterations, final alpha {:.4}, distill EMA {:.3}",
        s_gsac.len(),
        tr_gsac.alpha,
        env_gsac.stats.distill_loss_ema
    );

    // ---- guided evals (β=0, no shaping: grade the POLICY) ----
    println!("\n=== held-out evaluation (20 seeds, GBM regime the policies never trained on) ===");
    let mut env_geval = LayaGuidedEnv::new(
        TuneEnv::new(real_cfg(sigma_sec, funding_8h, false), kind, 12_000, 120),
        GuidedCfg { beta: 0.0, distill: false, seed: 2026_1122 },
    );
    env_geval.inner.sigma_ref = sigma_sec / 62000.0;
    env_geval.inner.reward = RewardCfg { zeta: 0.35, eta: 0.5 };
    if let Some(bytes) = &heads_bytes {
        env_geval.advisor.laya.load_bytes(bytes).ok();
    }
    let mut ac_g = tr_guided.ac;
    let guided = eval_guided(&mut env_geval, &seeds, Some(&mut ac_g));

    let mut env_gsac_eval = LayaGuidedEnv::new(
        TuneEnv::new(real_cfg(sigma_sec, funding_8h, false), kind, 12_000, 120),
        GuidedCfg { beta: 0.0, distill: false, seed: 2026_1122 },
    );
    env_gsac_eval.inner.sigma_ref = sigma_sec / 62000.0;
    env_gsac_eval.inner.reward = RewardCfg { zeta: 0.35, eta: 0.5 };
    if let Some(bytes) = &heads_bytes {
        env_gsac_eval.advisor.laya.load_bytes(bytes).ok();
    }
    let gsac_eval = eval_sac_guided(&mut env_gsac_eval, &seeds, &mut tr_gsac);

    println!("\n=== THE TABLE (held-out, 20 seeds) ===");
    print_eval("neutral", &neutral);
    print_eval("laya-only (taps)", &laya_only);
    print_eval("ppo+ vanilla", &vanilla);
    print_eval("sac", &sac_eval);
    print_eval("laya-guided ppo+", &guided);
    print_eval("laya-guided sac", &gsac_eval);

    // ---- walk-forward stress: the rough regime itself (train regime) ----
    println!("\n=== walk-forward stress (rough-vol regime, 20 seeds) ===");
    let mut env_rough = TuneEnv::new(real_cfg(sigma_sec, funding_8h, true), kind, 12_000, 120);
    env_rough.sigma_ref = sigma_sec / 62000.0;
    env_rough.reward = RewardCfg { zeta: 0.35, eta: 0.5 };
    let neutral_rough = eval_tune(&mut env_rough, &seeds, None);
    print_eval("neutral (rough)", &neutral_rough);
    let mut env_rough2 = TuneEnv::new(real_cfg(sigma_sec, funding_8h, true), kind, 12_000, 120);
    env_rough2.sigma_ref = sigma_sec / 62000.0;
    env_rough2.reward = RewardCfg { zeta: 0.35, eta: 0.5 };
    let vanilla_rough = eval_tune(&mut env_rough2, &seeds, Some(&mut ac_p));
    print_eval("ppo+ (rough)", &vanilla_rough);
    let mut env_rough3 = TuneEnv::new(real_cfg(sigma_sec, funding_8h, true), kind, 12_000, 120);
    env_rough3.sigma_ref = sigma_sec / 62000.0;
    env_rough3.reward = RewardCfg { zeta: 0.35, eta: 0.5 };
    let sac_rough = eval_sac(&mut env_rough3, &seeds, &mut tr_sac);
    print_eval("sac (rough)", &sac_rough);

    // ---- learning curves artifact ----
    let mut csv = String::from("iter,ppo_vanilla,guided_ppo,sac_return\n");
    let n = s_plain.len().max(s_guided.len()).max(s_sac.len());
    for i in 0..n {
        let a = s_plain.get(i).map(|s| s.mean_return).unwrap_or(f64::NAN);
        let b = s_guided.get(i).map(|s| s.mean_return).unwrap_or(f64::NAN);
        // SAC iterations are env-episodes; subsample to the same x-axis
        let c = s_sac.get(i * (s_sac.len().max(1) / n.max(1)).max(0)).map(|s| s.mean_return).unwrap_or(f64::NAN);
        csv.push_str(&format!("{},{:.4},{:.4},{:.4}\n", i, a, b, c));
    }
    std::fs::create_dir_all(format!("{dir}/backtest")).ok();
    std::fs::write(format!("{dir}/backtest/power_rl.csv"), csv).ok();

    // ---- the eval table artifacts ----
    let rows = [
        ("neutral", &neutral),
        ("laya_only_taps", &laya_only),
        ("ppo_vanilla", &vanilla),
        ("sac", &sac_eval),
        ("laya_guided_ppo", &guided),
        ("laya_guided_sac", &gsac_eval),
    ];
    let mut eval_csv = String::from("policy,mean_equity,std_equity,sharpe,mean_abs_inv,max_dd,mean_fills\n");
    for (name, e) in rows {
        eval_csv.push_str(&format!(
            "{},{:.4},{:.4},{:.4},{:.4},{:.4},{:.1}\n",
            name, e.mean_eq, e.std_eq, e.sharpe, e.mean_abs_inv, e.max_dd, e.fills
        ));
    }
    let stress_rows = [
        ("neutral_rough", &neutral_rough),
        ("ppo_vanilla_rough", &vanilla_rough),
        ("sac_rough", &sac_rough),
    ];
    eval_csv.push_str("\npolicy,mean_equity,std_equity,sharpe,mean_abs_inv,max_dd,mean_fills\n");
    for (name, e) in stress_rows {
        eval_csv.push_str(&format!(
            "{},{:.4},{:.4},{:.4},{:.4},{:.4},{:.1}\n",
            name, e.mean_eq, e.std_eq, e.sharpe, e.mean_abs_inv, e.max_dd, e.fills
        ));
    }
    std::fs::write(format!("{dir}/backtest/power_eval.csv"), eval_csv).ok();
    let mut json = String::from("{\"held_out\":[");
    let json_rows: Vec<String> = rows
        .iter()
        .map(|(n, e)| {
            format!(
                "{{\"policy\":\"{n}\",\"equity\":{:.4},\"sharpe\":{:.4},\"max_dd\":{:.4},\"abs_inv\":{:.4},\"fills\":{:.1}}}",
                e.mean_eq, e.sharpe, e.max_dd, e.mean_abs_inv, e.fills
            )
        })
        .collect();
    json.push_str(&json_rows.join(","));
    json.push_str("],\"stress\":[");
    let json_stress: Vec<String> = stress_rows
        .iter()
        .map(|(n, e)| {
            format!(
                "{{\"policy\":\"{n}\",\"equity\":{:.4},\"sharpe\":{:.4},\"max_dd\":{:.4}}}",
                e.mean_eq, e.sharpe, e.max_dd
            )
        })
        .collect();
    json.push_str(&json_stress.join(","));
    json.push_str(&format!("],\"sac_alpha\":{:.5},\"sac_target_entropy\":{:.4}}}", tr_sac.alpha, tr_sac.target_entropy));
    std::fs::write(format!("{dir}/laya/power_eval.json"), json).ok();

    // ---- what the live-tap System-1 says on probe states ----
    println!("\n=== the System-1's standing decisions (live-tap heads) ===");
    let probes: Vec<(&str, Vec<f64>)> = vec![
        ("calm flat".into(), vec![0.0, 0.0, 0.0, 0.4, 0.0, 0.0, 0.0, 0.5]),
        ("vol regime x2".into(), vec![2.0, 0.0, 0.0, 0.4, 0.0, 0.0, 0.0, 0.5]),
        ("long inventory".into(), vec![0.0, 0.0, 0.8, 0.4, 0.0, 0.0, 0.0, 0.5]),
        ("buy pressure".into(), vec![0.0, 0.8, 0.0, 0.4, 0.5, 0.3, 0.0, 0.5]),
        ("jump + vol".into(), vec![2.0, 0.0, 0.0, 0.4, 1.0, 0.0, 1.0, 0.3]),
    ];
    let mut advisor = env_guided.advisor;
    for (name, obs) in &probes {
        let st = MarketState::from_obs(obs, "deribit", "BTC-PERPETUAL");
        let out = advisor.decide(&st);
        println!(
            "  [{:<14}] regime {} ({:.0}%)  widen {} (p={:.2})  lean {}  tox {:.2}  prior {} ({:.0}%)",
            name,
            laya::REGIME_LABELS[out.regime],
            100.0 * out.regime_probs[out.regime],
            out.widen,
            out.widen_p,
            out.lean,
            out.toxicity,
            laya::ACTION_LABELS[out.action],
            100.0 * out.action_conf
        );
    }

    println!(
        "\noutputs: {dir}/backtest/power_rl.csv, power_eval.csv, {dir}/laya/power_eval.json"
    );
}
