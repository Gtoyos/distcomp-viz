//! Iterated immediate snapshot (IIS) from atomic read/write registers.
//!
//! Round `r` uses a fresh one-shot immediate-snapshot object `IS_r`, implemented with the
//! Borowsky–Gafni "levels" algorithm. Registers `V_r[i]` (value) and `L_r[i]` (level) are
//! single-writer; `L_r[i] = ⊥` counts as level `n + 1`. Code for `p_i` with input `v`:
//!
//! ```text
//!   V_r[i] := v
//!   for ℓ = n, n−1, …, 1:
//!       L_r[i] := ℓ
//!       S := {i} ∪ { j ≠ i : read L_r[j] ≤ ℓ }        // n − 1 separate reads
//!       if |S| ≥ ℓ: return { V_r[j] : j ∈ S }
//! ```
//!
//! The input of round 1 is the process's own id; the input of round `r + 1` is its view of
//! round `r`. Every `step` performs exactly one register operation.
//!
//! Other models (`Model`):
//! * `Snapshot`: `p_i` writes `V_r[i]` and then takes an atomic snapshot of `V_r`, implemented
//!   from the same registers by *double collect*: collect (read every other register one by one,
//!   in index order) until two consecutive collects are equal, and return that content. Equal
//!   collects mean nobody wrote in between, so the result is the content of `V_r` at one instant
//!   (linearizable). Every register is written once (⊥ → value), so at most `n − 1` collects can
//!   differ from the previous one: the scan finishes after at most `n + 1` collects (wait-free).
//!   Views satisfy self-inclusion and containment, but not immediacy.
//! * `Collect`: `p_i` writes `V_r[i]` and then reads the other registers one at a time, in any
//!   order (the order is part of the nondeterminism). Views satisfy self-inclusion only; the
//!   relation "p misses q" is acyclic, since a miss forces `p`'s write before `q`'s.

use crate::geom::{self, Mask, bits, popcount};
use crate::scheduler::{Rng, Scheduler};
use serde::Serialize;
use serde_json::{Value as Json, json};

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Phase {
    WriteVal,
    WriteLevel { level: u8 },
    Read { level: u8, next: u8, seen: Mask },
    /// Snapshot model: inside a double collect. `pass` counts collects (from 1), `next` is the
    /// register to read, `cur` the written registers seen in this collect (and `i`), `prev` the
    /// result of the previous collect.
    Scan { pass: u8, next: u8, cur: Mask, prev: Option<Mask> },
    /// Collect model: `read` = registers read so far, `seen` = the written ones among them (and `i`).
    Collect { read: Mask, seen: Mask },
    Done,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Model {
    /// Borowsky–Gafni levels from read/write registers.
    Immediate,
    /// Write, then one atomic scan.
    Snapshot,
    /// Write, then read the other registers one by one in any order.
    Collect,
}

impl Model {
    pub fn parse(s: &str) -> Option<Model> {
        match s {
            "imm" | "immediate" => Some(Model::Immediate),
            "atomic" | "snapshot" => Some(Model::Snapshot),
            "collect" => Some(Model::Collect),
            _ => None,
        }
    }
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Proc {
    pub round: usize,
    pub phase: Phase,
    /// `views[r]` = the set of processes `p` saw in round `r` (filled as rounds complete).
    pub views: Vec<Mask>,
    pub crashed: bool,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Core {
    pub n: usize,
    pub rounds: usize,
    pub procs: Vec<Proc>,
    /// `level[r][j]`: `L_r[j]`.
    pub level: Vec<Vec<Option<u8>>>,
    /// `val[r][j]`: `V_r[j]`, the input `p_j` wrote for round `r` (a set of process ids).
    pub val: Vec<Vec<Option<Mask>>>,
    pub model: Model,
}

#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case", tag = "op")]
pub enum Op {
    WriteVal { value: Vec<usize> },
    WriteLevel { level: u8 },
    ReadLevel { level: u8, target: usize, seen: Option<u8>, counted: bool },
    /// Snapshot model: a read inside the double collect. `end` is set on the last read of a
    /// collect: `Some(true)` if it equals the previous collect (the scan returns), `Some(false)`
    /// if it differs (collect again).
    ScanRead { target: usize, written: bool, pass: u8, end: Option<bool> },
    /// Collect model: read `V_r[target]`; `written` says whether it held a value.
    ReadReg { target: usize, written: bool },
    Crash,
}

#[derive(Clone, Debug, Serialize)]
pub struct Event {
    pub t: usize,
    pub proc: usize,
    pub round: usize,
    #[serde(flatten)]
    pub op: Op,
    /// Set when this step ends the process's immediate snapshot of `round`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub view: Option<Vec<usize>>,
    /// Index of the write that a read returned.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub src: Option<usize>,
}

pub fn ids(m: Mask) -> Vec<usize> {
    bits(m).collect()
}

impl Core {
    pub fn new(n: usize, rounds: usize) -> Core {
        Core::with_model(n, rounds, Model::Immediate)
    }

    pub fn with_model(n: usize, rounds: usize, model: Model) -> Core {
        assert!((1..=8).contains(&n) && rounds >= 1);
        Core {
            n,
            rounds,
            procs: (0..n)
                .map(|_| Proc { round: 0, phase: Phase::WriteVal, views: vec![], crashed: false })
                .collect(),
            level: vec![vec![None; n]; rounds],
            val: vec![vec![None; n]; rounds],
            model,
        }
    }

    /// The choices `p_i` has for its next step: in the collect model, which unread register to
    /// read (`Some(j)`); otherwise a single deterministic step (`None`).
    pub fn moves(&self, i: usize) -> Vec<Option<usize>> {
        if self.is_done(i) {
            return vec![];
        }
        match self.procs[i].phase {
            Phase::Collect { read, .. } => (0..self.n).filter(|&j| j != i && read >> j & 1 == 0).map(Some).collect(),
            _ => vec![None],
        }
    }

    pub fn apply(&mut self, i: usize, mv: Option<usize>) -> Option<(usize, Op, Option<Mask>)> {
        match mv {
            Some(j) => self.step_read(i, j),
            None => self.step(i),
        }
    }

    /// Collect model: `p_i` reads register `j` (which it has not read yet).
    pub fn step_read(&mut self, i: usize, j: usize) -> Option<(usize, Op, Option<Mask>)> {
        if self.is_done(i) || j >= self.n || j == i {
            return None;
        }
        let Phase::Collect { read, seen } = self.procs[i].phase else { return None };
        if read >> j & 1 == 1 {
            return None;
        }
        let r = self.procs[i].round;
        let written = self.val[r][j].is_some();
        let (read, seen) = (read | 1 << j, if written { seen | 1 << j } else { seen });
        let op = Op::ReadReg { target: j, written };
        if read == geom::full(self.n) & !(1 << i) {
            self.finish_round(i, seen);
            Some((r, op, Some(seen)))
        } else {
            self.procs[i].phase = Phase::Collect { read, seen };
            Some((r, op, None))
        }
    }

    fn finish_round(&mut self, i: usize, view: Mask) {
        let r = self.procs[i].round;
        let p = &mut self.procs[i];
        p.views.push(view);
        if r + 1 < self.rounds {
            p.round += 1;
            p.phase = Phase::WriteVal;
        } else {
            p.phase = Phase::Done;
        }
    }

    pub fn is_done(&self, i: usize) -> bool {
        self.procs[i].crashed || self.procs[i].phase == Phase::Done
    }

    pub fn all_done(&self) -> bool {
        (0..self.n).all(|i| self.is_done(i))
    }

    fn input(&self, i: usize) -> Mask {
        let p = &self.procs[i];
        if p.round == 0 { 1 << i } else { p.views[p.round - 1] }
    }

    fn first_other(&self, i: usize, from: usize) -> Option<usize> {
        (from..self.n).find(|&j| j != i)
    }

    /// One register operation by `p_i`. Returns the operation and, if it finished a round, the view.
    pub fn step(&mut self, i: usize) -> Option<(usize, Op, Option<Mask>)> {
        if self.is_done(i) {
            return None;
        }
        let n = self.n;
        let r = self.procs[i].round;
        match self.procs[i].phase {
            Phase::WriteVal => {
                let v = self.input(i);
                self.val[r][i] = Some(v);
                self.procs[i].phase = match self.model {
                    Model::Immediate => Phase::WriteLevel { level: n as u8 },
                    Model::Snapshot => Phase::Scan { pass: 1, next: self.first_other(i, 0).unwrap() as u8, cur: 1 << i, prev: None },
                    Model::Collect => Phase::Collect { read: 0, seen: 1 << i },
                };
                Some((r, Op::WriteVal { value: ids(v) }, None))
            }
            Phase::Collect { read, .. } => {
                // default read order: cyclic, starting after i
                let j = (1..n).map(|d| (i + d) % n).find(|&j| read >> j & 1 == 0)?;
                self.step_read(i, j)
            }
            Phase::Scan { pass, next, cur, prev } => {
                let j = next as usize;
                let written = self.val[r][j].is_some();
                let cur = if written { cur | 1 << j } else { cur };
                if let Some(nx) = self.first_other(i, j + 1) {
                    self.procs[i].phase = Phase::Scan { pass, next: nx as u8, cur, prev };
                    return Some((r, Op::ScanRead { target: j, written, pass, end: None }, None));
                }
                if prev == Some(cur) {
                    self.finish_round(i, cur);
                    Some((r, Op::ScanRead { target: j, written, pass, end: Some(true) }, Some(cur)))
                } else {
                    let first = self.first_other(i, 0).unwrap() as u8;
                    self.procs[i].phase = Phase::Scan { pass: pass + 1, next: first, cur: 1 << i, prev: Some(cur) };
                    Some((r, Op::ScanRead { target: j, written, pass, end: Some(false) }, None))
                }
            }
            Phase::WriteLevel { level } => {
                self.level[r][i] = Some(level);
                let next = self.first_other(i, 0).unwrap() as u8;
                self.procs[i].phase = Phase::Read { level, next, seen: 1 << i };
                Some((r, Op::WriteLevel { level }, None))
            }
            Phase::Read { level, next, seen } => {
                let j = next as usize;
                let x = self.level[r][j];
                let counted = x.is_some_and(|x| x <= level);
                let seen = if counted { seen | 1 << j } else { seen };
                let op = Op::ReadLevel { level, target: j, seen: x, counted };
                match self.first_other(i, j + 1) {
                    Some(nx) => {
                        self.procs[i].phase = Phase::Read { level, next: nx as u8, seen };
                        Some((r, op, None))
                    }
                    None if popcount(seen) >= level as usize => {
                        self.finish_round(i, seen);
                        Some((r, op, Some(seen)))
                    }
                    None => {
                        self.procs[i].phase = Phase::WriteLevel { level: level - 1 };
                        Some((r, op, None))
                    }
                }
            }
            Phase::Done => None,
        }
    }

    pub fn crash(&mut self, i: usize) -> Option<usize> {
        if self.is_done(i) {
            return None;
        }
        self.procs[i].crashed = true;
        Some(self.procs[i].round)
    }

    /// Barycentric position of each process's vertex after each round
    /// (`out[r][p]`, `None` if `p` did not finish round `r`).
    pub fn vertices(&self) -> Vec<Vec<Option<Vec<f64>>>> {
        let n = self.n;
        let mut prev: Vec<Option<Vec<f64>>> = (0..n).map(|p| Some(geom::corner(n, p))).collect();
        let mut out = Vec::new();
        for r in 0..self.rounds {
            let cur: Vec<Option<Vec<f64>>> = (0..n)
                .map(|p| self.procs[p].views.get(r).map(|&v| geom::place(p, v, &prev)))
                .collect();
            out.push(cur.clone());
            prev = cur;
        }
        out
    }

    fn next_text(&self, i: usize) -> String {
        let p = &self.procs[i];
        if p.crashed {
            return "crashed".into();
        }
        let r = p.round + 1;
        match p.phase {
            Phase::WriteVal => format!("next: write V{r}[p{i}]"),
            Phase::WriteLevel { level } => format!("next: write L{r}[p{i}] := {level}"),
            Phase::Read { level, next, .. } => format!("next: read L{r}[p{next}] (level {level})"),
            Phase::Scan { pass, next, .. } => format!("next: read V{r}[p{next}] (collect {pass})"),
            Phase::Collect { read, .. } => format!("next: collect ({} read)", popcount(read)),
            Phase::Done => "done".into(),
        }
    }

    pub fn state_json(&self) -> Json {
        let verts = self.vertices();
        json!({
            "n": self.n,
            "rounds": self.rounds,
            "all_done": self.all_done(),
            "procs": (0..self.n).map(|i| {
                let p = &self.procs[i];
                let pass = match p.phase { Phase::Scan { pass, .. } => Some(pass), _ => None };
                let prev = match p.phase { Phase::Scan { prev, .. } => prev.map(ids), _ => None };
                let (phase, level, next, seen) = match p.phase {
                    Phase::WriteVal => ("write_val", None, None, None),
                    Phase::WriteLevel { level } => ("write_level", Some(level), None, None),
                    Phase::Read { level, next, seen } => ("read", Some(level), Some(next), Some(ids(seen))),
                    Phase::Scan { next, cur, .. } => ("scan", None, Some(next), Some(ids(cur))),
                    Phase::Collect { seen, .. } => ("collect", None, None, Some(ids(seen))),
                    Phase::Done => ("done", None, None, None),
                };
                json!({
                    "round": p.round, "phase": phase, "level": level, "next": next, "seen": seen, "pass": pass, "prev": prev,
                    "views": p.views.iter().map(|&v| ids(v)).collect::<Vec<_>>(),
                    "crashed": p.crashed, "done": self.is_done(i),
                    "text": self.next_text(i),
                })
            }).collect::<Vec<_>>(),
            "vertices": verts,
            "level": self.level,
            "val": self.val.iter().map(|row| row.iter().map(|v| v.map(ids)).collect::<Vec<_>>()).collect::<Vec<_>>(),
        })
    }
}

pub struct Simulation {
    pub core: Core,
    reach: Option<Reach>,
    pub scheduler: Scheduler,
    rng: Rng,
    cursor: usize,
    events: Vec<Event>,
    /// `last_write[r][j]` = event index of the latest write to `L_r[j]`.
    last_write: Vec<Vec<Option<usize>>>,
    /// `last_val[r][j]` = event index of the write to `V_r[j]`.
    last_val: Vec<Vec<Option<usize>>>,
}

impl Simulation {
    pub fn new(n: usize, rounds: usize, seed: u64) -> Simulation {
        Simulation::with_model(n, rounds, seed, Model::Immediate)
    }

    pub fn with_model(n: usize, rounds: usize, seed: u64, model: Model) -> Simulation {
        Simulation {
            core: Core::with_model(n, rounds, model),
            reach: (rounds == 1 && n <= 4).then(|| Reach::new(n)),
            scheduler: Scheduler::Weighted { weights: vec![1.0; n] },
            rng: Rng::new(seed),
            cursor: 0,
            events: vec![],
            last_write: vec![vec![None; n]; rounds],
            last_val: vec![vec![None; n]; rounds],
        }
    }

    pub fn set_scheduler(&mut self, s: Scheduler) {
        self.scheduler = s;
        self.cursor = 0;
    }

    pub fn step_proc(&mut self, i: usize) -> Option<Event> {
        self.step_with(i, None)
    }

    /// Collect model: `p_i` reads register `j`.
    pub fn step_proc_read(&mut self, i: usize, j: usize) -> Option<Event> {
        self.step_with(i, Some(j))
    }

    fn step_with(&mut self, i: usize, mv: Option<usize>) -> Option<Event> {
        if i >= self.core.n {
            return None;
        }
        let (round, op, view) = self.core.apply(i, mv)?;
        let t = self.events.len();
        let src = match &op {
            Op::WriteLevel { .. } => {
                self.last_write[round][i] = Some(t);
                None
            }
            Op::WriteVal { .. } => {
                self.last_val[round][i] = Some(t);
                None
            }
            Op::ReadLevel { target, .. } => self.last_write[round][*target],
            Op::ReadReg { target, .. } | Op::ScanRead { target, .. } => self.last_val[round][*target],
            _ => None,
        };
        let e = Event { t, proc: i, round, op, view: view.map(ids), src };
        self.events.push(e.clone());
        Some(e)
    }

    pub fn crash_proc(&mut self, i: usize) -> Option<Event> {
        if i >= self.core.n {
            return None;
        }
        let round = self.core.crash(i)?;
        let e = Event { t: self.events.len(), proc: i, round, op: Op::Crash, view: None, src: None };
        self.events.push(e.clone());
        Some(e)
    }

    pub fn auto_step(&mut self) -> Option<Event> {
        let a = self.scheduler.pick(&self.core, &mut self.cursor, &mut self.rng)?;
        match a {
            crate::scheduler::Action::Step(i) => {
                // collect model: the random scheduler also picks which register to read
                let moves = self.core.moves(i);
                if moves.len() > 1 && matches!(self.scheduler, Scheduler::Weighted { .. }) {
                    let mv = moves[(self.rng.next_u64() % moves.len() as u64) as usize];
                    self.step_with(i, mv)
                } else {
                    self.step_proc(i)
                }
            }
            crate::scheduler::Action::Crash(i) => self.crash_proc(i),
        }
    }

    /// Reachable outcomes as JSON: a list of per-process views (`null` = no vertex).
    pub fn reach_json(&mut self) -> Option<String> {
        self.reach.as_ref()?; // single-round simulations only
        let core = self.core.clone();
        // the memo depends only on (n, model): share it across simulations, so rewinding is cheap
        let r = REACH_CACHE.with(|m| m.borrow_mut().entry((core.n, core.model)).or_insert_with(|| Reach::new(core.n)).reachable(&core));
        let v: Vec<Vec<Option<Vec<usize>>>> = r.iter().map(|o| o.iter().map(|m| m.map(ids)).collect()).collect();
        Some(serde_json::to_string(&v).unwrap())
    }

    pub fn state_json(&self) -> String {
        let mut s = self.core.state_json();
        s["t"] = json!(self.events.len());
        s.to_string()
    }
}

// ---------------------------------------------------------------------------------------------
// Reachable outcomes (single round): which simplices can this execution still end on, assuming
// no further crashes? An outcome is the vector of views (`None` for crashed processes).

pub type Outcome = Vec<Option<Mask>>;

thread_local! {
    static REACH_CACHE: std::cell::RefCell<std::collections::HashMap<(usize, Model), Reach>> = Default::default();
}

impl Core {
    /// Compact key of a single-round state (n ≤ 4).
    fn key(&self) -> u128 {
        assert!(self.n <= 4);
        let mut k: u128 = 0;
        for i in 0..self.n {
            let p = &self.procs[i];
            let (kind, l, nx, seen) = match p.phase {
                Phase::WriteVal => (0u128, 0u128, 0u128, 0u128),
                Phase::WriteLevel { level } => (1, level as u128, 0, 0),
                Phase::Read { level, next, seen } => (2, level as u128, next as u128, seen as u128),
                Phase::Done => (3, 0, 0, p.views[0] as u128),
                Phase::Scan { next, cur, .. } => (4, next as u128, 0, cur as u128),
                Phase::Collect { read, seen } => (5, (read & 7) as u128, (read >> 3 & 7) as u128, seen as u128),
            };
            let reg = self.level[0][i].map_or(0, |x| x as u128 + 1);
            let wrote = self.val[0][i].is_some() as u128;
            // the previous collect of a double collect (the pass number does not affect the future)
            let prev = match p.phase { Phase::Scan { prev: Some(m), .. } => 1 | (m as u128) << 1, _ => 0 };
            let v = (p.crashed as u128) | kind << 1 | l << 4 | nx << 7 | seen << 10 | reg << 16 | wrote << 19 | prev << 20;
            k |= v << (32 * i);
        }
        k
    }
}

/// Memoised reachability. Outcomes are interned; a set of outcomes is a bitset.
pub struct Reach {
    n: usize,
    pub outcomes: Vec<Outcome>,
    index: std::collections::HashMap<Outcome, usize>,
    memo: std::collections::HashMap<u128, Vec<u64>>,
}

impl Reach {
    pub fn new(n: usize) -> Reach {
        Reach { n, outcomes: vec![], index: Default::default(), memo: Default::default() }
    }

    fn intern(&mut self, o: Outcome) -> usize {
        if let Some(&i) = self.index.get(&o) {
            return i;
        }
        self.outcomes.push(o.clone());
        self.index.insert(o, self.outcomes.len() - 1);
        self.outcomes.len() - 1
    }

    fn set(bits: &mut Vec<u64>, i: usize) {
        if bits.len() <= i / 64 {
            bits.resize(i / 64 + 1, 0);
        }
        bits[i / 64] |= 1 << (i % 64);
    }

    fn go(&mut self, c: &Core) -> Vec<u64> {
        let k = c.key();
        if let Some(b) = self.memo.get(&k) {
            return b.clone();
        }
        let mut out = Vec::new();
        if c.all_done() {
            let o: Outcome = c.procs.iter().map(|p| p.views.first().copied()).collect();
            let i = self.intern(o);
            Self::set(&mut out, i);
        } else {
            for i in 0..self.n {
                if c.is_done(i) {
                    continue;
                }
                for mv in c.moves(i) {
                    let mut d = c.clone();
                    d.apply(i, mv);
                    let sub = self.go(&d);
                    if out.len() < sub.len() {
                        out.resize(sub.len(), 0);
                    }
                    for (a, b) in out.iter_mut().zip(&sub) {
                        *a |= b;
                    }
                }
            }
        }
        self.memo.insert(k, out.clone());
        out
    }

    pub fn memo_len(&self) -> usize {
        self.memo.len()
    }

    /// Every outcome reachable from `c` without further crashes (single-round cores only).
    pub fn reachable(&mut self, c: &Core) -> Vec<Outcome> {
        assert!(c.rounds == 1 && c.n == self.n);
        let bits = self.go(c);
        (0..bits.len() * 64)
            .filter(|&i| bits.get(i / 64).is_some_and(|w| w >> (i % 64) & 1 == 1))
            .map(|i| self.outcomes[i].clone())
            .collect()
    }
}
