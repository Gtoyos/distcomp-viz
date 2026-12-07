use bg_sim::scheduler::Scheduler;
use bg_sim::sim::{Core, Delta, Op, Phase, Prop, SimStep, Simulation, Val, View};
use std::collections::HashSet;

/// Safety in one state:
/// - safe agreement: simulators that resolved the same object hold the same value;
/// - the agreed steps form a run of the full-information protocol P: inputs are simulator
///   inputs, the k-th view of p_i contains p_i's k-th write, views are ordered by
///   containment (older states of each process) and grow along each process;
/// - a simulated decision is the min of the deciding view, at most t+1 distinct values,
///   and each simulator decides the decision of some simulated process;
/// - each crashed simulator blocks at most one simulated process.
fn check_safety(c: &Core) {
    let (n, t, m) = (c.n, c.t, c.m());
    let inputs: Vec<Val> = c.sims.iter().map(|s| s.input).collect();
    let mut all_views: Vec<(usize, View)> = vec![];
    let mut sim_decisions: Vec<Val> = vec![];
    for i in 0..n {
        // agreement on every object of p_i
        let xs: HashSet<Val> = c.sims.iter().filter_map(|s| s.local[i].x).collect();
        assert!(xs.len() <= 1, "input disagreement for p{i}: {c:?}");
        assert!(xs.iter().all(|x| inputs.contains(x)), "input not proposed: {c:?}");
        let longest = c.sims.iter().map(|s| &s.local[i].views).max_by_key(|v| v.len()).unwrap();
        for s in &c.sims {
            assert!(longest.starts_with(&s.local[i].views), "view disagreement for p{i}: {c:?}");
        }
        for (k, v) in longest.iter().enumerate() {
            assert_eq!(v.0[i].map(|e| e.s), Some(k as u32 + 1), "p{i}'s view {k} misses its latest write: {c:?}");
            if k > 0 {
                assert!(longest[k - 1].subset_of(v), "p{i}'s views shrink: {c:?}");
            }
            all_views.push((i, *v));
        }
        // earlier views did not decide: the simulators would have stopped p_i there
        for (k, v) in longest.iter().enumerate().take(longest.len().saturating_sub(1)) {
            assert_eq!(c.delta.apply(n, t, i, k + 1, v), None, "p{i} went on after deciding: {c:?}");
        }
        let last_d = longest.last().and_then(|v| c.delta.apply(n, t, i, longest.len(), v));
        if let Some(d) = last_d {
            sim_decisions.push(d);
        }
        for s in &c.sims {
            if let Some(d) = s.local[i].decided {
                assert_eq!(Some(d), last_d, "bad decision: {c:?}");
            }
        }
    }
    for (_, a) in &all_views {
        for (_, b) in &all_views {
            assert!(a.subset_of(b) || b.subset_of(a), "incomparable views {a:?} {b:?}: {c:?}");
        }
        assert!(a.0.iter().flatten().all(|e| inputs.contains(&e.x)), "view value not an input: {c:?}");
    }
    let mut distinct = sim_decisions.clone();
    distinct.sort();
    distinct.dedup();
    assert!(distinct.len() <= c.delta.max_values(n, t), "too many simulated decisions: {c:?}");
    for s in &c.sims {
        if let Some((v, i)) = s.decided {
            assert_eq!(s.local[i].decided, Some(v));
            assert!(sim_decisions.contains(&v));
        }
    }
    let crashed = c.sims.iter().filter(|s| s.crashed).count();
    let blocked = (0..n).filter(|&i| c.blocked(i).is_some()).count();
    assert!(blocked <= crashed, "{blocked} blocked with {crashed} crashed: {c:?}");
    // structural: a simulator holds level 1 in at most one object
    for q in 0..m {
        let ones = c.sa.iter().flatten().filter(|regs| matches!(regs[q], Some(r) if r.level == 1)).count();
        assert!(ones <= 1, "q{q} at level 1 in {ones} objects: {c:?}");
    }
}

/// Bound on a run to a decision: generous, a solo simulator needs about 6 operations per
/// simulated operation and P has 2 + (a few snapshots) operations per process.
fn bound(c: &Core) -> usize {
    200 * c.n * c.m()
}

/// Liveness from state c, if at most t simulators have crashed: with m = t + 1 every live
/// simulator decides running solo (wait-freedom); otherwise the live simulators decide under
/// round-robin.
fn check_liveness(c: &Core) {
    let crashed = c.sims.iter().filter(|s| s.crashed).count();
    if crashed > c.t {
        return;
    }
    let live: Vec<usize> = (0..c.m()).filter(|&q| !c.is_done(q)).collect();
    if c.m() <= c.t + 1 {
        for &q in &live {
            let mut d = c.clone();
            let mut k = 0;
            while d.step(q).is_some() {
                k += 1;
                assert!(k <= bound(c), "q{q} did not decide solo from {c:?}");
            }
            assert!(d.sims[q].decided.is_some());
            check_safety(&d);
        }
    } else {
        let mut d = c.clone();
        let mut k = 0;
        while !d.all_done() {
            for &q in &live {
                d.step(q);
            }
            k += 1;
            assert!(k <= bound(c), "round-robin did not finish from {c:?}");
        }
        check_safety(&d);
    }
}

/// BFS over every interleaving of simulator steps and up to `max_crashes` crashes, up to
/// `depth` actions (or until no new state). Returns the number of states.
fn explore(n: usize, t: usize, inputs: &[Val], max_crashes: usize, depth: usize) -> usize {
    explore_with(Delta::Min, n, t, inputs, max_crashes, depth)
}

fn explore_with(delta: Delta, n: usize, t: usize, inputs: &[Val], max_crashes: usize, depth: usize) -> usize {
    let start = Core::new(n, t, inputs).with_delta(delta);
    let m = start.m();
    let mut seen: HashSet<Core> = HashSet::new();
    seen.insert(start.clone());
    let mut frontier = vec![start];
    for _ in 0..depth {
        let mut next = vec![];
        for c in &frontier {
            check_safety(c);
            check_liveness(c);
            let crashed = c.sims.iter().filter(|s| s.crashed).count();
            for q in 0..m {
                let mut d = c.clone();
                if d.step(q).is_some() && seen.insert(d.clone()) {
                    next.push(d);
                }
                if crashed < max_crashes {
                    let mut d = c.clone();
                    if d.crash(q).is_some() && seen.insert(d.clone()) {
                        next.push(d);
                    }
                }
            }
        }
        if next.is_empty() {
            return seen.len();
        }
        frontier = next;
    }
    for c in &frontier {
        check_safety(c);
        check_liveness(c);
    }
    seen.len()
}

#[test]
fn exhaustive_two_simulators_three_processes() {
    // the classic case: t + 1 = 2 simulators run a 1-resilient protocol wait-free
    println!("n=3 t=1 m=2, ≤1 crash: {} states", explore(3, 1, &[0, 1], 1, usize::MAX));
}

#[test]
fn exhaustive_two_simulators_two_processes() {
    println!("n=2 t=1 m=2, ≤1 crash: {} states", explore(2, 1, &[0, 1], 1, usize::MAX));
}

#[test]
fn exhaustive_two_simulators_wait_free_protocol() {
    // P itself wait-free (t = n-1): any number of crashes
    println!("n=2 t=1 m=2, ≤2 crashes: {} states", explore(2, 1, &[0, 1], 2, usize::MAX));
}

#[test]
fn three_simulators_one_crash_bounded() {
    println!("n=3 t=1 m=3, ≤1 crash, depth 24: {} states", explore(3, 1, &[0, 1, 2], 1, 24));
}

#[test]
fn three_simulators_wait_free_bounded() {
    println!("n=3 t=2 m=3, ≤2 crashes, depth 22: {} states", explore(3, 2, &[0, 1, 2], 2, 22));
}

/// Random schedules with random crashes: safety at every step; termination when at most t
/// simulators crash.
fn random_runs(n: usize, t: usize, inputs: &[Val], runs: u64) {
    for delta in [Delta::Min, Delta::Own, Delta::Late] {
        random_runs_with(delta, n, t, inputs, runs);
    }
}

fn random_runs_with(delta: Delta, n: usize, t: usize, inputs: &[Val], runs: u64) {
    let m = inputs.len();
    for seed in 0..runs {
        let mut sim = Simulation::new(n, t, inputs, seed).with_delta(delta);
        sim.set_scheduler(Scheduler::Weighted { weights: vec![1.0; m] });
        // crash up to t simulators at pseudo-random times
        let crashes: Vec<(usize, usize)> = (0..(seed as usize % (t + 1)).min(m - 1))
            .map(|j| (((seed * 7 + j as u64 * 13) % 60) as usize, (seed as usize + j) % m))
            .collect();
        for step in 0..20_000 {
            for &(at, q) in &crashes {
                if at == step {
                    sim.crash_sim(q);
                }
            }
            check_safety(&sim.core);
            if sim.auto_step().is_none() {
                break;
            }
        }
        assert!(sim.core.all_done(), "n={n} t={t} m={m} seed {seed} did not terminate");
        check_safety(&sim.core);
    }
}

#[test]
fn random_classic() {
    random_runs(3, 1, &[0, 1], 400);
}

#[test]
fn random_larger() {
    random_runs(4, 1, &[0, 1], 200);
    random_runs(4, 2, &[0, 1, 2], 200);
    random_runs(3, 1, &[0, 1, 2], 200);
    random_runs(4, 3, &[0, 1, 2, 3], 100);
    random_runs(5, 1, &[0, 1], 100);
    random_runs(5, 2, &[0, 1, 2], 100);
    random_runs(5, 4, &[0, 1, 2, 3, 4], 60);
    random_runs(5, 2, &[0, 1, 2, 3, 4], 60);
}

#[test]
fn solo_simulator_runs_everyone() {
    // alone, q0 simulates all inputs, all writes, then one snapshot of p0 that sees everyone
    for n in 2..=4 {
        let mut sim = Simulation::new(n, 1, &[0, 1], 1);
        sim.set_scheduler(Scheduler::Solo { proc: 0 });
        let mut k = 0;
        while sim.auto_step().is_some() {
            k += 1;
        }
        assert_eq!(k, 4 * n + n + 5, "n={n}");
        assert_eq!(sim.core.sims[0].decided, Some((0, 0)));
    }
}

/// q1 runs until it has entered SA[1][0] (p1's input), then crashes: p1 is blocked forever,
/// q0 still decides, from a process other than p1.
#[test]
fn crash_in_unsafe_zone_blocks_one_process() {
    let mut sim = Simulation::new(3, 1, &[0, 1], 1);
    loop {
        let e = sim.step_sim(1).unwrap();
        if matches!(e.step.op, Op::SaEnter { i: 1, k: 0, .. }) {
            break;
        }
    }
    let e = sim.crash_sim(1).unwrap();
    assert_eq!(e.step.op, Op::Crash { unsafe_sa: Some((1, 0)) });
    assert_eq!(e.step.blocks, Some(1));
    sim.set_scheduler(Scheduler::Solo { proc: 0 });
    while sim.auto_step().is_some() {}
    let (_, from) = sim.core.sims[0].decided.expect("q0 decides");
    assert_ne!(from, 1);
    assert_eq!(sim.core.blocked(1), Some((1, 0)));
    assert!(sim.core.sims[0].local[1].x.is_none(), "p1 never got an input");
}

#[test]
fn crash_outside_unsafe_zone_blocks_nothing() {
    let mut sim = Simulation::new(3, 1, &[0, 1], 1);
    loop {
        let e = sim.step_sim(1).unwrap();
        if matches!(e.step.op, Op::SaExit { .. }) {
            break;
        }
    }
    let e = sim.crash_sim(1).unwrap();
    assert_eq!(e.step.op, Op::Crash { unsafe_sa: None });
    assert_eq!(e.step.blocks, None);
    sim.set_scheduler(Scheduler::Solo { proc: 0 });
    while sim.auto_step().is_some() {}
    assert!(sim.core.sims[0].decided.is_some());
    assert!((0..3).all(|i| sim.core.blocked(i).is_none()));
}

/// t + 1 = 2 crashes among 3 simulators, each inside the input object of a different process:
/// two of three simulated processes are blocked before writing, the third never sees n - t = 2
/// values, and the last simulator runs forever without deciding.
#[test]
fn too_many_crashes_block_the_simulation() {
    let mut sim = Simulation::new(3, 1, &[0, 1, 2], 1);
    // q1 enters SA[0][0], q2 enters SA[1][0] (after skipping nothing: q2 visits p0 first)
    sim.step_sim(1).unwrap(); // q1: enter SA[0][0]
    sim.crash_sim(1).unwrap();
    // q2: p0 is blocked by q1, so it moves to p1 and enters SA[1][0]
    loop {
        let e = sim.step_sim(2).unwrap();
        if matches!(e.step.op, Op::SaEnter { i: 1, k: 0, .. }) {
            break;
        }
    }
    let e = sim.crash_sim(2).unwrap();
    assert_eq!(e.step.blocks, Some(1));
    sim.set_scheduler(Scheduler::Solo { proc: 0 });
    for _ in 0..5_000 {
        sim.auto_step().expect("q0 never stops");
    }
    assert!(sim.core.sims[0].decided.is_none());
    assert_eq!(sim.core.blocked(0), Some((1, 0)));
    assert_eq!(sim.core.blocked(1), Some((2, 0)));
    let views = &sim.core.sims[0].local[2].views;
    assert!(views.len() > 100 && views.iter().all(|v| v.size() == 1), "p2 keeps seeing only itself");
}

#[test]
fn late_proposer_defers() {
    // q0 completes SA[0][0] alone; q1 then proposes, sees level 2, writes 0, adopts q0's input
    let mut sim = Simulation::new(3, 1, &[0, 1], 1);
    for _ in 0..4 {
        sim.step_sim(0).unwrap();
    }
    assert_eq!(sim.core.agreed(0, 0), Some(Prop::Input(0)));
    sim.step_sim(1).unwrap();
    let e = sim.step_sim(1).unwrap();
    assert!(matches!(e.step.op, Op::SaScan { level: 0, .. }));
    sim.step_sim(1).unwrap();
    let e = sim.step_sim(1).unwrap();
    assert!(matches!(e.step.op, Op::SaResolve { result: Some(Prop::Input(0)), .. }));
    assert_eq!(e.step.sim_step, None, "already agreed: not a new simulated step");
    assert_eq!(sim.core.sims[1].local[0].x, Some(0));
}

#[test]
fn resolve_waits_for_unsafe_proposer() {
    let mut sim = Simulation::new(3, 1, &[0, 1], 1);
    sim.step_sim(1).unwrap(); // q1 enters SA[0][0] (level 1)
    for _ in 0..3 {
        sim.step_sim(0).unwrap(); // q0 enter, scan, exit
    }
    let e = sim.step_sim(0).unwrap();
    assert!(matches!(e.step.op, Op::SaResolve { result: None, i: 0, .. }));
    assert_eq!(sim.core.sims[0].at, 1, "q0 moves on to p1");
    assert!(matches!(sim.core.sims[0].phase, Phase::Enter { .. }));
}

#[test]
fn first_agreement_is_reported_once() {
    let mut sim = Simulation::new(2, 1, &[0, 1], 3);
    sim.set_scheduler(Scheduler::Weighted { weights: vec![1.0, 1.0] });
    while sim.auto_step().is_some() {}
    let mut inputs = 0;
    let mut writes = 0;
    for e in &sim.log {
        match e.step.sim_step {
            Some(SimStep::Input { .. }) => inputs += 1,
            Some(SimStep::Write { value, .. }) if value.s == 1 => writes += 1,
            _ => {}
        }
    }
    assert_eq!((inputs, writes), (2, 2));
}

#[test]
fn exhaustive_other_decision_maps() {
    // Own stops exactly when Min does: exhaustive. Late runs longer: bounded depth.
    println!("Own n=3 t=1 m=2, ≤1 crash: {} states", explore_with(Delta::Own, 3, 1, &[0, 1], 1, usize::MAX));
    println!("Late n=3 t=1 m=2, ≤1 crash, depth 44: {} states", explore_with(Delta::Late, 3, 1, &[0, 1], 1, 44));
}

/// δ does not change the simulated run: under the same schedule, every agreed step is the
/// same until the first decision.
#[test]
fn decision_map_only_moves_the_decision() {
    for seed in 0..50 {
        let run = |delta| {
            let mut sim = Simulation::new(4, 2, &[0, 1, 2], seed).with_delta(delta);
            sim.set_scheduler(Scheduler::Weighted { weights: vec![1.0; 3] });
            while sim.auto_step().is_some() {}
            let first = sim.log.iter().position(|e| e.step.decide.is_some()).expect("someone decides");
            (first, sim.log.iter().map(|e| (e.step.sim, e.step.op.clone())).collect::<Vec<_>>())
        };
        let ((fa, a), (fb, b)) = (run(Delta::Min), run(Delta::Late));
        assert!(fb >= fa, "seed {seed}: Late decides before Min");
        assert_eq!(a[..=fa], b[..=fa], "seed {seed}: the runs differ before the first decision");
    }
}
