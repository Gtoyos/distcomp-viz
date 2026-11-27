//! Obstruction-free consensus from atomic read/write registers, built as a chain of
//! adopt-commit objects. Every `step` performs exactly one register operation.
//!
//! Layer 1 — adopt-commit object `AC_r` (registers `A_r[0..n]`, `B_r[0..n]`, fresh per round):
//!   phases `WriteA`, `CollectA`, `WriteB`, `CollectB`; returns commit/adopt.
//!   Coherence: if anyone commits `w`, every process returns `w`.
//! Layer 2 — consensus loop: `ReadD`, `ReadH`, `WriteH`, then `AC_r.propose(pref)`,
//!   then `WriteD` on commit or the next round on adopt.
//!   `D` (decision) lets one commit finish everyone; `H` (round hint) lets laggards jump
//!   ahead. Both are shortcuts: `D` only ever holds a committed value and `H` only carries
//!   preferences held by processes at that round, i.e. legal adopt-commit inputs.

use crate::scheduler::{Action, Rng, Scheduler};
use serde::Serialize;
use serde_json::{json, Value as Json};
use std::collections::HashMap;

pub type Value = u8;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize)]
pub struct BEntry {
    pub flag: bool,
    pub value: Value,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize)]
pub struct Hint {
    pub round: usize,
    pub value: Value,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Phase {
    ReadD,
    ReadH,
    WriteH,
    WriteD,
    WriteA,
    CollectA { next: usize, unanimous: bool },
    WriteB { flag: bool },
    CollectB { next: usize, any_unflagged: bool, flagged: Option<Value> },
    Done,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Proc {
    pub pref: Value,
    pub round: usize,
    pub phase: Phase,
    pub decided: Option<Value>,
    /// Crash-stop: a crashed process takes no further steps; its registers stay as written.
    pub crashed: bool,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Core {
    /// With `false` the `D` and `H` shortcuts are disabled: a plain chain of adopt-commit objects.
    pub opt: bool,
    pub procs: Vec<Proc>,
    pub d: Option<Value>,
    pub h: Option<Hint>,
    pub a: Vec<Vec<Option<Value>>>,
    pub b: Vec<Vec<Option<BEntry>>>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Op {
    ReadD { seen: Option<Value> },
    ReadH { seen: Option<Hint> },
    WriteH { hround: usize, value: Value },
    WriteD { value: Value },
    WriteA { value: Value },
    ReadA { target: usize, seen: Option<Value> },
    WriteB { flag: bool, value: Value },
    ReadB { target: usize, seen: Option<BEntry> },
    /// The process stops forever (not a register operation).
    Crash,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Outcome {
    Commit { value: Value },
    Adopt { old: Value, new: Value },
    /// Decided by reading `D`.
    Learn { value: Value },
    /// Caught up to a later round via `H`.
    Jump { from_round: usize, to_round: usize, old: Value, new: Value },
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Step {
    pub proc: usize,
    pub round: usize,
    #[serde(flatten)]
    pub op: Op,
    pub outcome: Option<Outcome>,
}

/// First index `j >= from`, `j < n`, `j != me`.
fn first_other(me: usize, from: usize, n: usize) -> Option<usize> {
    (from..n).find(|&j| j != me)
}

impl Core {
    pub fn new(proposals: &[Value]) -> Core {
        Core::with_options(proposals, true)
    }

    pub fn with_options(proposals: &[Value], opt: bool) -> Core {
        let n = proposals.len();
        let first = if opt { Phase::ReadD } else { Phase::WriteA };
        let mut core = Core {
            opt,
            procs: proposals
                .iter()
                .map(|&v| Proc { pref: v, round: 0, phase: first.clone(), decided: None, crashed: false })
                .collect(),
            d: None,
            h: None,
            a: vec![],
            b: vec![],
        };
        core.ensure_round(0, n);
        core
    }

    fn ensure_round(&mut self, r: usize, n: usize) {
        while self.a.len() <= r {
            self.a.push(vec![None; n]);
            self.b.push(vec![None; n]);
        }
    }

    /// Will take no further steps: finished or crashed.
    pub fn is_done(&self, i: usize) -> bool {
        self.procs[i].phase == Phase::Done || self.procs[i].crashed
    }

    pub fn all_done(&self) -> bool {
        (0..self.procs.len()).all(|i| self.is_done(i))
    }

    /// Crash process `i`. `None` if it already finished or crashed.
    pub fn crash(&mut self, i: usize) -> Option<Step> {
        if i >= self.procs.len() || self.is_done(i) {
            return None;
        }
        self.procs[i].crashed = true;
        Some(Step { proc: i, round: self.procs[i].round, op: Op::Crash, outcome: None })
    }

    /// Perform process `i`'s next register operation. `None` if it has decided or crashed.
    pub fn step(&mut self, i: usize) -> Option<Step> {
        if self.procs[i].crashed {
            return None;
        }
        let opt = self.opt;
        let n = self.procs.len();
        let mut p = self.procs[i].clone();
        let r = p.round;
        let mut outcome = None;

        let op = match p.phase.clone() {
            Phase::Done => return None,
            Phase::ReadD => {
                let seen = self.d;
                match seen {
                    Some(v) => {
                        p.decided = Some(v);
                        p.pref = v;
                        p.phase = Phase::Done;
                        outcome = Some(Outcome::Learn { value: v });
                    }
                    None => p.phase = Phase::ReadH,
                }
                Op::ReadD { seen }
            }
            Phase::ReadH => {
                let seen = self.h;
                match seen {
                    Some(h) if h.round > r => {
                        outcome = Some(Outcome::Jump {
                            from_round: r,
                            to_round: h.round,
                            old: p.pref,
                            new: h.value,
                        });
                        p.round = h.round;
                        p.pref = h.value;
                        p.phase = Phase::WriteA;
                    }
                    Some(h) if h.round == r => p.phase = Phase::WriteA,
                    _ => p.phase = Phase::WriteH,
                }
                Op::ReadH { seen }
            }
            Phase::WriteH => {
                self.h = Some(Hint { round: r, value: p.pref });
                p.phase = Phase::WriteA;
                Op::WriteH { hround: r, value: p.pref }
            }
            Phase::WriteD => {
                let value = p.decided.expect("WriteD only after commit");
                self.d = Some(value);
                p.phase = Phase::Done;
                Op::WriteD { value }
            }
            Phase::WriteA => {
                self.ensure_round(r, n);
                self.a[r][i] = Some(p.pref);
                p.phase = match first_other(i, 0, n) {
                    Some(j) => Phase::CollectA { next: j, unanimous: true },
                    None => Phase::WriteB { flag: true },
                };
                Op::WriteA { value: p.pref }
            }
            Phase::CollectA { next, unanimous } => {
                let seen = self.a[r][next];
                let unanimous = unanimous && seen.map_or(true, |v| v == p.pref);
                p.phase = match first_other(i, next + 1, n) {
                    Some(j) => Phase::CollectA { next: j, unanimous },
                    None => Phase::WriteB { flag: unanimous },
                };
                Op::ReadA { target: next, seen }
            }
            Phase::WriteB { flag } => {
                let written = p.pref;
                self.b[r][i] = Some(BEntry { flag, value: p.pref });
                match first_other(i, 0, n) {
                    Some(j) => {
                        p.phase = Phase::CollectB {
                            next: j,
                            any_unflagged: !flag,
                            flagged: flag.then_some(p.pref),
                        };
                    }
                    None => {
                        let flagged = flag.then_some(p.pref);
                        outcome = Some(finish(&mut p, !flag, flagged, opt));
                    }
                }
                Op::WriteB { flag, value: written }
            }
            Phase::CollectB { next, mut any_unflagged, mut flagged } => {
                let seen = self.b[r][next];
                if let Some(e) = seen {
                    if e.flag {
                        flagged = Some(e.value);
                    } else {
                        any_unflagged = true;
                    }
                }
                match first_other(i, next + 1, n) {
                    Some(j) => p.phase = Phase::CollectB { next: j, any_unflagged, flagged },
                    None => outcome = Some(finish(&mut p, any_unflagged, flagged, opt)),
                }
                Op::ReadB { target: next, seen }
            }
        };

        self.procs[i] = p;
        Some(Step { proc: i, round: r, op, outcome })
    }

    /// Description of the operation process `i` will perform next.
    pub fn pending(&self, i: usize) -> Json {
        let p = &self.procs[i];
        if p.crashed {
            return json!({ "op": "crashed" });
        }
        match &p.phase {
            Phase::Done => json!({ "op": "done" }),
            Phase::ReadD => json!({ "op": "read_d" }),
            Phase::ReadH => json!({ "op": "read_h" }),
            Phase::WriteH => json!({ "op": "write_h" }),
            Phase::WriteD => json!({ "op": "write_d" }),
            Phase::WriteA => json!({ "op": "write_a" }),
            Phase::CollectA { next, .. } => json!({ "op": "read_a", "target": next }),
            Phase::WriteB { .. } => json!({ "op": "write_b" }),
            Phase::CollectB { next, .. } => json!({ "op": "read_b", "target": next }),
        }
    }
}

fn finish(p: &mut Proc, any_unflagged: bool, flagged: Option<Value>, opt: bool) -> Outcome {
    if !any_unflagged {
        let value = flagged.unwrap_or(p.pref);
        p.decided = Some(value);
        p.pref = value;
        p.phase = if opt { Phase::WriteD } else { Phase::Done };
        Outcome::Commit { value }
    } else {
        let new = flagged.unwrap_or(p.pref);
        let old = p.pref;
        p.pref = new;
        p.round += 1;
        p.phase = if opt { Phase::ReadD } else { Phase::WriteA };
        Outcome::Adopt { old, new }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Reg {
    A,
    B,
    D,
    H,
}

#[derive(Clone, Debug, Serialize)]
pub struct Event {
    pub t: usize,
    #[serde(flatten)]
    pub step: Step,
    /// For reads: time of the write that produced the value read (if any).
    pub src: Option<usize>,
}

pub struct Simulation {
    pub core: Core,
    pub t: usize,
    pub log: Vec<Event>,
    last_write: HashMap<(Reg, usize, usize), usize>,
    scheduler: Scheduler,
    cursor: usize,
    rng: Rng,
}

impl Simulation {
    pub fn new(proposals: &[Value], seed: u64) -> Simulation {
        Simulation::with_options(proposals, seed, true)
    }

    pub fn with_options(proposals: &[Value], seed: u64, opt: bool) -> Simulation {
        Simulation {
            core: Core::with_options(proposals, opt),
            t: 0,
            log: vec![],
            last_write: HashMap::new(),
            scheduler: Scheduler::RoundRobin,
            cursor: 0,
            rng: Rng::new(seed),
        }
    }

    pub fn set_scheduler(&mut self, s: Scheduler) {
        self.scheduler = s;
        self.cursor = 0;
    }

    pub fn step_proc(&mut self, i: usize) -> Option<Event> {
        if i >= self.core.procs.len() {
            return None;
        }
        let step = self.core.step(i)?;
        Some(self.record(step))
    }

    pub fn crash_proc(&mut self, i: usize) -> Option<Event> {
        let step = self.core.crash(i)?;
        Some(self.record(step))
    }

    fn record(&mut self, step: Step) -> Event {
        let i = step.proc;
        let mut src = None;
        match &step.op {
            Op::Crash => {}
            Op::WriteD { .. } => {
                self.last_write.insert((Reg::D, 0, 0), self.t);
            }
            Op::WriteH { .. } => {
                self.last_write.insert((Reg::H, 0, 0), self.t);
            }
            Op::ReadD { .. } => src = self.last_write.get(&(Reg::D, 0, 0)).copied(),
            Op::ReadH { .. } => src = self.last_write.get(&(Reg::H, 0, 0)).copied(),
            Op::WriteA { .. } => {
                self.last_write.insert((Reg::A, step.round, i), self.t);
            }
            Op::WriteB { .. } => {
                self.last_write.insert((Reg::B, step.round, i), self.t);
            }
            Op::ReadA { target, .. } => {
                src = self.last_write.get(&(Reg::A, step.round, *target)).copied();
            }
            Op::ReadB { target, .. } => {
                src = self.last_write.get(&(Reg::B, step.round, *target)).copied();
            }
        }
        let ev = Event { t: self.t, step, src };
        self.t += 1;
        self.log.push(ev.clone());
        ev
    }

    /// Let the scheduler choose a step (or crash) and perform it.
    pub fn auto_step(&mut self) -> Option<Event> {
        match self.scheduler.pick(&self.core, &mut self.cursor, &mut self.rng)? {
            Action::Step(i) => self.step_proc(i),
            Action::Crash(i) => self.crash_proc(i),
        }
    }

    pub fn state_json(&self) -> String {
        let n = self.core.procs.len();
        let procs: Vec<Json> = (0..n)
            .map(|i| {
                let p = &self.core.procs[i];
                json!({
                    "pref": p.pref,
                    "round": p.round,
                    "decided": p.decided,
                    "crashed": p.crashed,
                    "pending": self.core.pending(i),
                })
            })
            .collect();
        let decided: Vec<Value> = self.core.procs.iter().filter_map(|p| p.decided).collect();
        json!({
            "t": self.t,
            "n": n,
            "procs": procs,
            "opt": self.core.opt,
            "d": self.core.d,
            "h": self.core.h,
            "a": self.core.a,
            "b": self.core.b,
            "all_done": self.core.all_done(),
            "agreement": decided.windows(2).all(|w| w[0] == w[1]),
            "scheduler": self.scheduler,
        })
        .to_string()
    }

    pub fn events_json(&self, from: usize) -> String {
        serde_json::to_string(&self.log[from.min(self.log.len())..]).unwrap()
    }
}
