// Diagnostic: inventory-control cross-seed probe for the dynamic-sizing
// change. Run with `cargo run -p engine --example probe_sizes`.
//
// Findings (8 seeds, 1h horizon):
//  - AS / HJB (price-inventory-aware): mean |q| 0.2-6.9 — the
//    reservation skew and the size taper reinforce each other;
//  - micro (micro-price anchor, price-UNaware): mean 3.6-15.4, max
//    bounded by the risk engine's cap — dynamic sizing is a wash vs
//    fixed sizes for it (better on 5/8 seeds) since its balance was
//    always fill-symmetry + risk-cap, not price skew;
//  - static: drifts 0.1-9.5.
use engine::config::EngineConfig;
use engine::mm::run_backtest;
use engine::strategy::StrategyKind;

fn main() {
    let mut cfg = EngineConfig::default();
    cfg.horizon = 3600.0;
    cfg.dt = 0.1;
    println!("run_backtest trajectories: mean |q| / max |q| per seed");
    println!("seed | static | micro | as    | hjb");
    let kinds = [
        StrategyKind::Static,
        StrategyKind::MicroPrice,
        StrategyKind::UnifiedAs,
        StrategyKind::HjbPolicy,
    ];
    for seed in [3u64, 5, 7, 11, 13, 21, 33, 42] {
        let row: Vec<String> = kinds
            .iter()
            .map(|k| {
                let m = run_backtest(cfg.clone(), *k, seed);
                format!("{:5.1}/{:3}", m.inventory_abs_mean, m.inventory_abs_max)
            })
            .collect();
        println!("{:4} | {}", seed, row.join(" | "));
    }
}
