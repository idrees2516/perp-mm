use engine::config::{EngineConfig, Fees, MidModel};
use engine::strategy::StrategyKind;
use rl::env::{Env, TuneEnv};

fn main() {
    let mut c = EngineConfig::default();
    c.s0 = 62000.0;
    c.tick_size = 0.5;
    c.lot_size = 0.01;
    c.mid = MidModel::Gbm { sigma: 8.17 };
    c.dt = 0.05;
    c.horizon = 600.0;
    c.fees = Fees { taker: 0.00035, maker: 0.00015 };
    c.funding_interval = 28_800.0;
    c.funding_rate = 0.00001;
    c.max_inventory = 20;
    c.levels = 3;
    c.gamma = 5.0e-4;
    let mut env = TuneEnv::new(c, StrategyKind::MultiLevel, 12_000, 120);
    let mut rng = micro::Rng::new(999);
    let mut obs = env.reset(&mut rng);
    for d in 0..100 {
        let (o, r, done) = env.step(0, &mut rng);
        let (f, tf, inv, cash, fees) = env.venue_state();
        if d % 10 == 0 || f > 0 {
            println!("d {:3} r {:8.2} obs[0]={:+.2} fills={} takers={} inv={} cash={:.2} fees={:.2}",
                d, r, o[0], f, tf, inv, cash, fees);
        }
        obs = o;
        if done { break; }
    }
    let (f, tf, inv, cash, fees) = env.venue_state();
    println!("FINAL fills={} takers={} inv={} cash={:.2} fees={:.2} equity-path: obs[0] last {:+.2}", f, tf, inv, cash, fees, obs[0]);
    let _ = obs;
}
