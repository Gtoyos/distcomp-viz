//! BG simulation: `m` simulators q0..q(m-1) run a `t`-resilient protocol P for `n` simulated
//! processes p0..p(n-1). Every `step` of a simulator performs exactly one operation on
//! snapshot memory (a write of its own register, or an atomic snapshot of an array).
//!
//! Simulated protocol P: the full-information protocol with a decision map δ. Code for p_i:
//! `loop { M[i] := state_i; V := snapshot(M); if δ(V) != ⊥ { decide δ(V) } }`, where state_i
//! is p_i's input followed by every view it has seen. Any algorithm for snapshot memory is
//! this protocol plus some δ. A register holds (s, x): p_i's s-th state and its input; the
//! full nested state is determined by p_i's first s - 1 agreed views, so nothing is lost.
//! Here δ(V) = min of the inputs in V if |V| >= n - t, else ⊥: with at most t crashes this
//! solves (t+1)-set agreement.
//!
//! Simulator q (input v_q) visits p0, p1, .. round-robin and advances the visited process
//! by one simulated operation:
//!   - its input:          agree on x_i through SA[i][0], proposing v_q;
//!   - its write:          write its next state into q's copy MEM[q][i] (deterministic);
//!   - its k-th snapshot:  snapshot MEM, merge the copies into a view V, agree on p_i's view
//!                         through SA[i][k], proposing V.
//! If agreement is not reached yet (`resolve` returns ⊥) q moves on to the next process and
//! retries later. q decides as soon as a simulated process decides.
//!
//! Safe agreement SA (registers R[0..m], one per simulator, levels 0/1/2):
//!   propose(v): R[q] := (v, 1); S := snapshot(R); R[q] := (v, 0 if some level 2 in S else 2)
//!   resolve():  S := snapshot(R); ⊥ if some level 1 in S, else the value of the smallest q'
//!               with level 2.
//! Between its first and last write (the *unsafe zone*) a crashed proposer blocks `resolve`
//! forever. A simulator is in at most one unsafe zone at a time, so each crash blocks at
//! most one simulated process.

use crate::scheduler::{Action, Rng, Scheduler};
use serde::{Deserialize, Serialize, Serializer};
use serde_json::{json, Value as Json};

pub type Val = u8;
pub const MAXN: usize = 5;
pub const MAXM: usize = 5;

/// Content of a simulated register M[j]: p_j's `s`-th state (s >= 1), whose input is `x`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize)]
pub struct Entry {
    pub s: u32,
    pub x: Val,
}

/// A simulated snapshot: entry j is the latest state of p_j in M, or ⊥.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct View(pub [Option<Entry>; MAXN]);

impl View {
    pub fn size(&self) -> usize {
        self.0.iter().filter(|v| v.is_some()).count()
    }
    pub fn contains(&self, j: usize) -> bool {
        self.0[j].is_some()
    }
    /// Smallest input in the view.
    pub fn min(&self) -> Option<Val> {
        self.0.iter().flatten().map(|e| e.x).min()
    }
    /// `self` is an earlier snapshot than `other`: every state in it is in `other` or older.
    pub fn subset_of(&self, other: &View) -> bool {
        (0..MAXN).all(|j| match (self.0[j], other.0[j]) {
            (None, _) => true,
            (Some(a), Some(b)) => a.x == b.x && a.s <= b.s,
            _ => false,
        })
    }
}

impl Serialize for View {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        self.0.serialize(s)
    }
}

/// The decision map δ of the simulated algorithm: it maps the state of p_i after its k-th
/// snapshot (k >= 1) with view V to a decision, or ⊥. The simulated run does not depend on δ;
/// δ only says when the simulators stop and what they output.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Delta {
    /// min input in V once |V| >= n - t: (t+1)-set agreement.
    #[default]
    Min,
    /// p_i's own input once |V| >= n - t: n-set agreement (each decides its own input).
    Own,
    /// min input in V once |V| >= n - t, from the 2nd snapshot on: (t+1)-set agreement, later.
    Late,
}

impl Delta {
    pub fn apply(self, n: usize, t: usize, i: usize, k: usize, view: &View) -> Option<Val> {
        if view.size() < n - t {
            return None;
        }
        match self {
            Delta::Min => view.min(),
            Delta::Own => view.0[i].map(|e| e.x),
            Delta::Late => if k >= 2 { view.min() } else { None },
        }
    }
    /// Bound on the number of distinct decisions the task allows.
    pub fn max_values(self, n: usize, t: usize) -> usize {
        match self {
            Delta::Own => n,
            Delta::Min | Delta::Late => t + 1,
        }
    }
}

/// What a simulator proposes to a safe-agreement object.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Prop {
    Input(Val),
    View(View),
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize)]
pub struct SaReg {
    pub prop: Prop,
    pub level: u8,
}

/// The next simulated operation of p_i, as far as one simulator has simulated it.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    Input,
    Write,
    Snap,
}

/// One simulator's knowledge of simulated process p_i.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Local {
    pub x: Option<Val>,
    /// Agreed snapshots so far; the next one is number `views.len() + 1`.
    pub views: Vec<View>,
    pub stage: Stage,
    /// Already proposed to the current safe-agreement object (only `resolve` remains).
    pub proposed: bool,
    pub decided: Option<Val>,
}

impl Local {
    /// Index of the safe-agreement object p_i is at: 0 for the input, k for snapshot k.
    pub fn sa_index(&self) -> usize {
        match self.stage {
            Stage::Input => 0,
            _ => self.views.len() + 1,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Phase {
    MemWrite,
    MemSnap,
    Enter { prop: Prop },
    Scan { prop: Prop },
    Exit { prop: Prop, level: u8 },
    Resolve,
    Done,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Simulator {
    pub input: Val,
    /// The simulated process being visited.
    pub at: usize,
    pub phase: Phase,
    pub local: Vec<Local>,
    /// Decided value and the simulated process it came from.
    pub decided: Option<(Val, usize)>,
    pub crashed: bool,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Core {
    pub n: usize,
    pub t: usize,
    pub delta: Delta,
    pub sims: Vec<Simulator>,
    /// MEM[q][i]: simulator q's copy of simulated register M[i]. Row q is written only by q.
    pub mem: Vec<Vec<Option<Entry>>>,
    /// SA[i][k]: safe-agreement object for p_i's k-th operation; registers indexed by simulator.
    pub sa: Vec<Vec<Vec<Option<SaReg>>>>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Op {
    MemWrite { i: usize, value: Entry },
    MemSnap { i: usize, k: usize, view: View },
    SaEnter { i: usize, k: usize, prop: Prop },
    SaScan { i: usize, k: usize, regs: Vec<Option<SaReg>>, level: u8 },
    SaExit { i: usize, k: usize, level: u8 },
    SaResolve { i: usize, k: usize, regs: Vec<Option<SaReg>>, result: Option<Prop> },
    /// Not a memory operation. `unsafe_sa`: the object whose unsafe zone it dies in.
    Crash { unsafe_sa: Option<(usize, usize)> },
}

/// A simulated operation that took effect for the first time at this step.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SimStep {
    Input { i: usize, value: Val },
    Write { i: usize, value: Entry },
    Snap { i: usize, k: usize, view: View, decide: Option<Val> },
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Step {
    pub sim: usize,
    #[serde(flatten)]
    pub op: Op,
    pub sim_step: Option<SimStep>,
    /// The simulator decides at this step: (value, simulated process it comes from).
    pub decide: Option<(Val, usize)>,
    /// For a crash: the simulated process this crash blocks, if any.
    pub blocks: Option<usize>,
}

impl Core {
    pub fn new(n: usize, t: usize, inputs: &[Val]) -> Core {
        assert!((1..=MAXN).contains(&n) && t < n && (1..=MAXM).contains(&inputs.len()));
        let m = inputs.len();
        let local = Local { x: None, views: vec![], stage: Stage::Input, proposed: false, decided: None };
        Core {
            n,
            t,
            delta: Delta::Min,
            sims: inputs
                .iter()
                .map(|&v| Simulator {
                    input: v,
                    at: 0,
                    phase: Phase::Enter { prop: Prop::Input(v) },
                    local: vec![local.clone(); n],
                    decided: None,
                    crashed: false,
                })
                .collect(),
            mem: vec![vec![None; n]; m],
            sa: vec![vec![vec![None; m]]; n],
        }
    }

    pub fn with_delta(mut self, delta: Delta) -> Core {
        self.delta = delta;
        self
    }

    pub fn m(&self) -> usize {
        self.sims.len()
    }

    /// Will take no further steps: decided or crashed.
    pub fn is_done(&self, q: usize) -> bool {
        self.sims[q].phase == Phase::Done || self.sims[q].crashed
    }

    pub fn all_done(&self) -> bool {
        (0..self.m()).all(|q| self.is_done(q))
    }

    /// Union of the copies: the latest state of each p_j that any simulator wrote.
    fn merged(&self) -> View {
        let mut v = View::default();
        for row in &self.mem {
            for (j, e) in row.iter().enumerate() {
                if let Some(e) = e {
                    if v.0[j].map_or(true, |o| o.s < e.s) {
                        v.0[j] = Some(*e);
                    }
                }
            }
        }
        v
    }

    /// The safe-agreement object whose unsafe zone simulator q is in.
    pub fn unsafe_zone(&self, q: usize) -> Option<(usize, usize)> {
        let s = &self.sims[q];
        match s.phase {
            Phase::Scan { .. } | Phase::Exit { .. } => Some((s.at, s.local[s.at].sa_index())),
            _ => None,
        }
    }

    /// Simulators that are live and have not resolved SA[i][k] yet.
    fn waiting_on(&self, i: usize, k: usize) -> Vec<usize> {
        (0..self.m())
            .filter(|&q| !self.is_done(q))
            .filter(|&q| {
                let l = &self.sims[q].local[i];
                l.decided.is_none() && l.sa_index() <= k
            })
            .collect()
    }

    /// p_i is blocked: a crashed simulator sits at level 1 in an object of p_i that nobody has
    /// resolved, or that some live simulator still has to resolve. Returns (crashed simulator, k).
    pub fn blocked(&self, i: usize) -> Option<(usize, usize)> {
        for (k, regs) in self.sa[i].iter().enumerate() {
            for (r, reg) in regs.iter().enumerate() {
                if self.sims[r].crashed
                    && matches!(reg, Some(SaReg { level: 1, .. }))
                    && (self.agreed(i, k).is_none() || !self.waiting_on(i, k).is_empty())
                {
                    return Some((r, k));
                }
            }
        }
        None
    }

    /// The agreed value of SA[i][k], if some simulator has resolved it.
    pub fn agreed(&self, i: usize, k: usize) -> Option<Prop> {
        self.sims.iter().find_map(|s| {
            let l = &s.local[i];
            if k == 0 {
                l.x.map(Prop::Input)
            } else {
                l.views.get(k - 1).map(|v| Prop::View(*v))
            }
        })
    }

    /// The first phase of a visit to p_i by simulator q.
    fn visit(&self, q: usize, i: usize) -> Phase {
        let l = &self.sims[q].local[i];
        match (l.stage, l.proposed) {
            (_, true) => Phase::Resolve,
            (Stage::Input, false) => Phase::Enter { prop: Prop::Input(self.sims[q].input) },
            (Stage::Write, _) => Phase::MemWrite,
            (Stage::Snap, false) => Phase::MemSnap,
        }
    }

    fn next_visit(&mut self, q: usize) {
        let i = (self.sims[q].at + 1) % self.n;
        self.sims[q].at = i;
        self.sims[q].phase = self.visit(q, i);
    }

    fn ensure_sa(&mut self, i: usize, k: usize) {
        let m = self.m();
        while self.sa[i].len() <= k {
            self.sa[i].push(vec![None; m]);
        }
    }

    /// Crash simulator q. `None` if it already decided or crashed.
    pub fn crash(&mut self, q: usize) -> Option<Step> {
        if q >= self.m() || self.is_done(q) {
            return None;
        }
        let unsafe_sa = self.unsafe_zone(q);
        self.sims[q].crashed = true;
        let blocks = unsafe_sa.and_then(|(i, k)| (!self.waiting_on(i, k).is_empty()).then_some(i));
        Some(Step { sim: q, op: Op::Crash { unsafe_sa }, sim_step: None, decide: None, blocks })
    }

    /// Perform simulator q's next memory operation. `None` if it has decided or crashed.
    pub fn step(&mut self, q: usize) -> Option<Step> {
        if q >= self.m() || self.is_done(q) {
            return None;
        }
        let i = self.sims[q].at;
        let k = self.sims[q].local[i].sa_index();
        let mut sim_step = None;
        let mut decide = None;

        let op = match self.sims[q].phase {
            Phase::Done => return None,
            Phase::MemWrite => {
                let l = &self.sims[q].local[i];
                let value = Entry { s: l.views.len() as u32 + 1, x: l.x.expect("write after input") };
                if self.mem.iter().all(|row| row[i].map_or(true, |e| e.s < value.s)) {
                    sim_step = Some(SimStep::Write { i, value });
                }
                self.mem[q][i] = Some(value);
                let l = &mut self.sims[q].local[i];
                l.stage = Stage::Snap;
                l.proposed = false;
                self.next_visit(q);
                Op::MemWrite { i, value }
            }
            Phase::MemSnap => {
                let view = self.merged();
                self.sims[q].phase = Phase::Enter { prop: Prop::View(view) };
                Op::MemSnap { i, k, view }
            }
            Phase::Enter { prop } => {
                self.ensure_sa(i, k);
                self.sa[i][k][q] = Some(SaReg { prop, level: 1 });
                self.sims[q].local[i].proposed = true;
                self.sims[q].phase = Phase::Scan { prop };
                Op::SaEnter { i, k, prop }
            }
            Phase::Scan { prop } => {
                let regs = self.sa[i][k].clone();
                let level = if regs.iter().flatten().any(|r| r.level == 2) { 0 } else { 2 };
                self.sims[q].phase = Phase::Exit { prop, level };
                Op::SaScan { i, k, regs, level }
            }
            Phase::Exit { prop, level } => {
                self.sa[i][k][q] = Some(SaReg { prop, level });
                self.sims[q].phase = Phase::Resolve;
                Op::SaExit { i, k, level }
            }
            Phase::Resolve => {
                let regs = self.sa[i][k].clone();
                let result = if regs.iter().flatten().any(|r| r.level == 1) {
                    None
                } else {
                    regs.iter().flatten().find(|r| r.level == 2).map(|r| r.prop)
                };
                match result {
                    None => self.next_visit(q),
                    Some(prop) => {
                        let first = self.agreed(i, k).is_none();
                        let (n, t, delta) = (self.n, self.t, self.delta);
                        let l = &mut self.sims[q].local[i];
                        l.proposed = false;
                        match prop {
                            Prop::Input(v) => {
                                l.x = Some(v);
                                l.stage = Stage::Write;
                                if first {
                                    sim_step = Some(SimStep::Input { i, value: v });
                                }
                            }
                            Prop::View(view) => {
                                l.views.push(view);
                                let d = delta.apply(n, t, i, l.views.len(), &view);
                                l.decided = d;
                                l.stage = Stage::Write;
                                if first {
                                    sim_step = Some(SimStep::Snap { i, k, view, decide: d });
                                }
                            }
                        }
                        if let Some(v) = l.decided {
                            self.sims[q].decided = Some((v, i));
                            self.sims[q].phase = Phase::Done;
                            decide = Some((v, i));
                        } else {
                            self.next_visit(q);
                        }
                    }
                }
                Op::SaResolve { i, k, regs, result }
            }
        };
        Some(Step { sim: q, op, sim_step, decide, blocks: None })
    }

    /// Description of the operation simulator q will perform next.
    pub fn pending(&self, q: usize) -> Json {
        let s = &self.sims[q];
        if s.crashed {
            return json!({ "op": "crashed" });
        }
        let i = s.at;
        let k = s.local[i].sa_index();
        match s.phase {
            Phase::Done => json!({ "op": "done" }),
            Phase::MemWrite => json!({ "op": "mem_write", "i": i }),
            Phase::MemSnap => json!({ "op": "mem_snap", "i": i, "k": k }),
            Phase::Enter { .. } => json!({ "op": "sa_enter", "i": i, "k": k }),
            Phase::Scan { .. } => json!({ "op": "sa_scan", "i": i, "k": k }),
            Phase::Exit { level, .. } => json!({ "op": "sa_exit", "i": i, "k": k, "level": level }),
            Phase::Resolve => json!({ "op": "sa_resolve", "i": i, "k": k }),
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Event {
    pub t: usize,
    #[serde(flatten)]
    pub step: Step,
}

pub struct Simulation {
    pub core: Core,
    pub t: usize,
    pub log: Vec<Event>,
    scheduler: Scheduler,
    cursor: usize,
    rng: Rng,
}

impl Simulation {
    pub fn new(n: usize, t: usize, inputs: &[Val], seed: u64) -> Simulation {
        Simulation { core: Core::new(n, t, inputs), t: 0, log: vec![], scheduler: Scheduler::RoundRobin, cursor: 0, rng: Rng::new(seed) }
    }

    pub fn with_delta(mut self, delta: Delta) -> Simulation {
        self.core.delta = delta;
        self
    }

    pub fn set_scheduler(&mut self, s: Scheduler) {
        self.scheduler = s;
        self.cursor = 0;
    }

    pub fn step_sim(&mut self, q: usize) -> Option<Event> {
        let step = self.core.step(q)?;
        Some(self.record(step))
    }

    pub fn crash_sim(&mut self, q: usize) -> Option<Event> {
        let step = self.core.crash(q)?;
        Some(self.record(step))
    }

    fn record(&mut self, step: Step) -> Event {
        let ev = Event { t: self.t, step };
        self.t += 1;
        self.log.push(ev.clone());
        ev
    }

    /// Let the scheduler choose a step (or crash) and perform it.
    pub fn auto_step(&mut self) -> Option<Event> {
        match self.scheduler.pick(&self.core, &mut self.cursor, &mut self.rng)? {
            Action::Step(q) => self.step_sim(q),
            Action::Crash(q) => self.crash_sim(q),
        }
    }

    pub fn state_json(&self) -> String {
        let c = &self.core;
        let (n, m) = (c.n, c.m());
        let sims: Vec<Json> = (0..m)
            .map(|q| {
                let s = &c.sims[q];
                json!({
                    "input": s.input,
                    "at": s.at,
                    "decided": s.decided,
                    "crashed": s.crashed,
                    "unsafe": c.unsafe_zone(q),
                    "pending": c.pending(q),
                    "progress": s.local.iter().map(|l| json!({ "stage": l.stage, "k": l.sa_index(), "proposed": l.proposed, "x": l.x, "decided": l.decided })).collect::<Vec<_>>(),
                })
            })
            .collect();
        let procs: Vec<Json> = (0..n)
            .map(|i| {
                let x = c.agreed(i, 0).map(|p| match p {
                    Prop::Input(v) => v,
                    Prop::View(_) => unreachable!(),
                });
                let views: Vec<View> = (1..).map_while(|k| match c.agreed(i, k) {
                    Some(Prop::View(v)) => Some(v),
                    _ => None,
                }).collect();
                let decided = views.last().and_then(|v| c.delta.apply(n, c.t, i, views.len(), v));
                json!({
                    "x": x,
                    "written": c.mem.iter().filter_map(|row| row[i].map(|e| e.s)).max(),
                    "views": views,
                    "decided": decided,
                    "blocked": c.blocked(i),
                })
            })
            .collect();
        let decisions: Vec<Val> = c.sims.iter().filter_map(|s| s.decided.map(|d| d.0)).collect();
        let mut distinct = decisions.clone();
        distinct.sort();
        distinct.dedup();
        json!({
            "t": self.t,
            "n": n,
            "res": c.t,
            "delta": c.delta,
            "m": m,
            "sims": sims,
            "procs": procs,
            "mem": c.mem,
            "sa": c.sa,
            "all_done": c.all_done(),
            "distinct": distinct.len(),
            "scheduler": self.scheduler,
        })
        .to_string()
    }

    pub fn events_json(&self, from: usize) -> String {
        serde_json::to_string(&self.log[from.min(self.log.len())..]).unwrap()
    }
}
