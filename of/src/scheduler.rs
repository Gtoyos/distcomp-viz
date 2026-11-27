use crate::sim::Core;
use serde::{Deserialize, Serialize};

/// xorshift64* — small, deterministic, good enough for scheduling.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        let s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        Rng(if s == 0 { 1 } else { s })
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// What the scheduler asks the system to do next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Step(usize),
    Crash(usize),
}

impl Action {
    /// `"3"` is a step of p3, `"x3"` a crash of p3.
    pub fn parse(tok: &str) -> Option<Action> {
        let tok = tok.trim();
        match tok.strip_prefix(['x', 'X']) {
            Some(rest) => rest.parse().ok().map(Action::Crash),
            None => tok.parse().ok().map(Action::Step),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Scheduler {
    /// Strict alternation, one step each. Lockstep on two processes with
    /// different proposals is a livelock.
    RoundRobin,
    /// Each step, pick an undecided process with probability proportional to its weight.
    Weighted { weights: Vec<f64> },
    /// Only `proc` ever runs: the obstruction-freedom scenario.
    Solo { proc: usize },
    /// Repeat a fixed sequence of tokens (`"0"` = step p0, `"x2"` = crash p2); tokens that
    /// refer to finished or crashed processes are skipped.
    Pattern { seq: Vec<String> },
}

impl Scheduler {
    pub fn pick(&self, core: &Core, cursor: &mut usize, rng: &mut Rng) -> Option<Action> {
        let n = core.procs.len();
        match self {
            Scheduler::RoundRobin => (0..n).find_map(|k| {
                let j = (*cursor + k) % n;
                (!core.is_done(j)).then(|| {
                    *cursor = (j + 1) % n;
                    Action::Step(j)
                })
            }),
            Scheduler::Solo { proc } => {
                (*proc < n && !core.is_done(*proc)).then_some(Action::Step(*proc))
            }
            Scheduler::Weighted { weights } => {
                let live: Vec<usize> = (0..n).filter(|&j| !core.is_done(j)).collect();
                if live.is_empty() {
                    return None;
                }
                let w = |j: usize| weights.get(j).copied().unwrap_or(0.0).max(0.0);
                let total: f64 = live.iter().map(|&j| w(j)).sum();
                if total <= 0.0 {
                    return Some(Action::Step(live[(rng.next_u64() % live.len() as u64) as usize]));
                }
                let mut x = rng.next_f64() * total;
                for &j in &live {
                    x -= w(j);
                    if x < 0.0 {
                        return Some(Action::Step(j));
                    }
                }
                live.last().map(|&j| Action::Step(j))
            }
            Scheduler::Pattern { seq } => {
                let acts: Vec<Action> = seq.iter().filter_map(|t| Action::parse(t)).collect();
                for _ in 0..acts.len() {
                    let a = acts[*cursor % acts.len()];
                    *cursor += 1;
                    match a {
                        Action::Step(i) | Action::Crash(i) if i < n && !core.is_done(i) => return Some(a),
                        _ => {}
                    }
                }
                None
            }
        }
    }
}
