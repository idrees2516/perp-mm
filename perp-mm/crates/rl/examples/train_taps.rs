//! Train the Laya System-1 heads on the LIVE-CAPTURED taps — real
//! Deribit tape, real DVOL, real Hyperliquid stream, real option tapes
//! — with a time-ordered train/val split, early stopping, and a
//! held-out calibration report. The checkpoint drops straight into the
//! RL loop (`power_suite` loads it) and the guided env keeps
//! distilling online.
//!
//! Outputs:
//! - `data/laya/heads_live.bin` — the trained checkpoint (LAYA1)
//! - `data/laya/taps_train.csv` — per-epoch train/val learning curves
//! - `data/laya/taps_eval.json` — per-head held-out accuracy / ECE /
//!   temperature vs majority baselines + throughput stats
//!
//! `cargo run --release -p rl --example train_taps`

use std::time::Instant;

use micro::Rng;

use rl::taps::{train_on_taps, TapDataset, TapTrainCfg};

fn data_dir() -> String {
    std::env::var("PERP_MM_DATA").unwrap_or_else(|_| "/home/z/my-project/perp-mm/data".into())
}

fn main() {
    let dir = data_dir();
    println!("=== Laya System-1: training on LIVE-CAPTURED taps ({dir}) ===\n");
    let t0 = Instant::now();
    let dataset = TapDataset::load(&dir);
    dataset.report.print();
    println!("  ingest time       : {:.2} s", t0.elapsed().as_secs_f64());

    if dataset.supervised.is_empty() {
        println!("\nno supervised taps found — nothing to train");
        return;
    }

    // ---- train ----
    println!("\ntraining: time-ordered 70/30 split, minibatch-Adam distillation, early stop");
    let (mut advisor, out) = train_on_taps(&dataset, TapTrainCfg::default());
    println!(
        "  {} train / {} val rows — stopped at epoch {} (best val loss {:.4}), {:.1} s, {:.0} rows/s",
        out.train_rows, out.val_rows, out.stopped_epoch, out.best_val_loss, out.train_seconds, out.rows_per_second
    );

    // ---- per-head held-out report ----
    println!("\n=== held-out head report (validation tail of the real tapes) ===");
    println!(
        "{:<13} {:<7} {:>10} {:>10} {:>7} {:>9}",
        "head", "kind", "accuracy", "majority", "tau", "ECE"
    );
    for h in &out.heads {
        let beat = if h.val_accuracy > h.baseline + 1e-6 { '+' } else { ' ' };
        println!(
            "{:<13} {:<7} {:>9.1}%{} {:>9.1}% {:>7.2} {:>9.3}",
            h.qid,
            h.kind,
            100.0 * h.val_accuracy,
            beat,
            100.0 * h.baseline,
            h.tau,
            h.val_ece
        );
    }

    // ---- the System-1 reading REAL venue books (the unlabeled taps) ----
    println!("\n=== the trained System-1 reading the REAL venue books ===");
    for p in &dataset.probes {
        let d = advisor.decide(&p.state);
        let reg = laya::REGIME_LABELS[d.regime];
        let act = laya::ACTION_LABELS[d.action];
        println!(
            "  {:<12} mid {:>10.1}  spread {:>5.1} bps  -> regime {:>5} ({:.0}%)  prior {:>7} ({:.0}%)  tox {:.2}",
            p.venue,
            p.mid,
            p.spread_bps,
            reg,
            100.0 * d.regime_probs[d.regime],
            act,
            100.0 * d.action_conf,
            d.toxicity
        );
    }

    // ---- decision latency under the trained weights ----
    let n = 20_000usize;
    let state = if let Some(p) = dataset.probes.first() {
        p.state.clone()
    } else {
        laya::MarketState::from_obs(&[0.5, 0.1, 0.0, 0.4, 0.2, 0.0, 0.0, 0.5], "deribit", "BTC-PERP")
    };
    let t1 = Instant::now();
    for _ in 0..n {
        let _ = advisor.decide(&state);
    }
    let per_us = t1.elapsed().as_secs_f64() * 1e6 / n as f64;
    println!("\ndecision latency after training: {:.2} µs per full question set ({} decisions)", per_us, n);

    // ---- artifacts ----
    let out_dir = format!("{dir}/laya");
    std::fs::create_dir_all(&out_dir).ok();
    let bytes = advisor.laya.save_bytes();
    std::fs::write(format!("{out_dir}/heads_live.bin"), &bytes).ok();
    let mut csv = String::from("epoch,train_loss,val_loss\n");
    let k = out.train_curve.len().max(1);
    for (i, (a, b)) in out.train_curve.iter().zip(out.val_curve.iter()).enumerate() {
        if i % (k / 40).max(1) == 0 || i + 1 == k {
            csv.push_str(&format!("{},{:.5},{:.5}\n", i, a, b));
        }
    }
    std::fs::write(format!("{out_dir}/taps_train.csv"), csv).ok();
    std::fs::write(format!("{out_dir}/taps_eval.json"), out.to_json(&dataset.report)).ok();
    println!(
        "\noutputs: {out_dir}/heads_live.bin ({} bytes), taps_train.csv, taps_eval.json",
        bytes.len()
    );
    let _ = Rng::new(0); // keep micro in scope for parity with other examples
}
